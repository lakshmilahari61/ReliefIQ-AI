"""Core prediction, resource gap analysis, and dashboard analytics service."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from sqlalchemy import func

from config import BaseConfig
from models.database_models import District, PredictionHistory, ResourceInventory, db
from models.ml_model import get_model_metadata, predict_batch, predict_single

PRIORITY_ORDER = {
    "Critical": 0,
    "High": 1,
    "Medium": 2,
    "Low": 3,
    "Sufficient": 4,
}


def compute_gap_analysis(predicted_demand: float, available_inventory: float) -> dict[str, Any]:
    """Calculate gap, status, shortage percentage, and priority level safely.

    Rules:
    - Resource Gap = Predicted Demand - Available Inventory
    - Positive gap -> SHORTAGE
    - Negative gap -> SURPLUS
    - Zero gap     -> BALANCED
    - Shortage %   = (Shortage / Predicted Demand) * 100 (0 when demand <= 0)
    - Priority:
        Critical:   >= 50%
        High:       >= 30%
        Medium:     >= 10%
        Low:        > 0% and < 10%
        Sufficient: no shortage
    """
    demand = round(max(0.0, float(predicted_demand)), 0)
    available = round(max(0.0, float(available_inventory)), 0)
    gap = demand - available

    if gap > 0:
        status = "SHORTAGE"
        shortage_qty = gap
        surplus_qty = 0.0
    elif gap < 0:
        status = "SURPLUS"
        shortage_qty = 0.0
        surplus_qty = abs(gap)
    else:
        status = "BALANCED"
        shortage_qty = 0.0
        surplus_qty = 0.0

    if demand <= 0:
        shortage_pct = 0.0
    else:
        shortage_pct = round((shortage_qty / demand) * 100.0, 1)

    if shortage_qty <= 0:
        priority = "Sufficient"
    elif shortage_pct >= 50.0:
        priority = "Critical"
    elif shortage_pct >= 30.0:
        priority = "High"
    elif shortage_pct >= 10.0:
        priority = "Medium"
    else:
        priority = "Low"

    coverage_pct = 100.0 if demand <= 0 else round(min(200.0, (available / demand) * 100.0), 1)

    return {
        "predicted_demand": demand,
        "available_inventory": available,
        "resource_gap": gap,
        "shortage_quantity": shortage_qty,
        "surplus_quantity": surplus_qty,
        "shortage_percentage": shortage_pct,
        "coverage_percentage": coverage_pct,
        "status": status,
        "priority": priority,
    }


def get_inventory_totals_map() -> dict[tuple[int, str], float]:
    """Return aggregated available inventory keyed by (district_id, resource_category)."""
    rows = (
        db.session.query(
            ResourceInventory.district_id,
            ResourceInventory.resource_category,
            func.coalesce(func.sum(ResourceInventory.available_quantity), 0.0),
        )
        .group_by(ResourceInventory.district_id, ResourceInventory.resource_category)
        .all()
    )
    return {(int(d_id), str(cat)): float(total) for d_id, cat, total in rows}


def get_all_gap_records(
    district_filter: str | None = None,
    category_filter: str | None = None,
    priority_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Run batch ML predictions across all districts x resource categories and compute gaps."""
    districts = District.query.order_by(District.name.asc()).all()
    if not districts:
        return []

    inventory_map = get_inventory_totals_map()
    feature_rows: list[dict[str, Any]] = []
    pairs: list[tuple[District, str]] = []

    for district in districts:
        if district_filter and district.name.lower() != district_filter.lower() and str(district.id) != str(district_filter):
            continue
        for category in BaseConfig.RESOURCE_CATEGORIES:
            if category_filter and category.lower() != category_filter.lower():
                continue
            pairs.append((district, category))
            feature_rows.append(district.to_feature_dict(category))

    if not pairs:
        return []

    predicted_values = predict_batch(feature_rows)
    records: list[dict[str, Any]] = []

    for (district, category), predicted in zip(pairs, predicted_values):
        available = inventory_map.get((district.id, category), 0.0)
        gap = compute_gap_analysis(predicted, available)
        if priority_filter and gap["priority"].lower() != priority_filter.lower():
            continue
        records.append(
            {
                "district_id": district.id,
                "district_name": district.name,
                "district_code": district.code,
                "region": district.region,
                "disaster_type": district.disaster_type,
                "disaster_severity": district.disaster_severity,
                "severity_label": BaseConfig.SEVERITY_LABELS.get(district.disaster_severity, "Moderate"),
                "affected_population": district.affected_population,
                "population_density": round(district.population_density, 1),
                "days_since_disaster": district.days_since_disaster,
                "rainfall_mm": round(district.rainfall_mm, 1),
                "temperature_c": round(district.temperature_c, 1),
                "road_accessibility": round(district.road_accessibility, 2),
                "resource_category": category,
                "unit": BaseConfig.RESOURCE_UNITS.get(category, "units"),
                **gap,
            }
        )

    records.sort(
        key=lambda r: (
            PRIORITY_ORDER.get(r["priority"], 99),
            -r["shortage_percentage"],
            -r["shortage_quantity"],
            r["district_name"],
        )
    )
    return records


def build_district_summaries(gap_records: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Aggregate resource gap rows into per-district summary cards."""
    records = gap_records if gap_records is not None else get_all_gap_records()
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[row["district_id"]].append(row)

    summaries: list[dict[str, Any]] = []
    for d_id, items in grouped.items():
        first = items[0]
        total_demand = sum(x["predicted_demand"] for x in items)
        total_available = sum(x["available_inventory"] for x in items)
        total_shortage = sum(x["shortage_quantity"] for x in items)
        total_surplus = sum(x["surplus_quantity"] for x in items)

        worst_item = min(items, key=lambda x: (PRIORITY_ORDER.get(x["priority"], 99), -x["shortage_percentage"]))
        critical_count = sum(1 for x in items if x["priority"] == "Critical")
        high_count = sum(1 for x in items if x["priority"] == "High")
        shortage_count = sum(1 for x in items if x["status"] == "SHORTAGE")

        # Average shortage percentage across resource categories (normalized across units)
        avg_shortage_pct = round(sum(x["shortage_percentage"] for x in items) / max(1, len(items)), 1)
        avg_coverage_pct = round(sum(min(100.0, x["coverage_percentage"]) for x in items) / max(1, len(items)), 1)

        summaries.append(
            {
                "district_id": d_id,
                "district_name": first["district_name"],
                "district_code": first["district_code"],
                "region": first["region"],
                "disaster_type": first["disaster_type"],
                "disaster_severity": first["disaster_severity"],
                "severity_label": first["severity_label"],
                "affected_population": first["affected_population"],
                "days_since_disaster": first["days_since_disaster"],
                "road_accessibility": first["road_accessibility"],
                "total_demand": total_demand,
                "total_available": total_available,
                "total_shortage": total_shortage,
                "total_surplus": total_surplus,
                "avg_shortage_percentage": avg_shortage_pct,
                "avg_coverage_percentage": avg_coverage_pct,
                "critical_count": critical_count,
                "high_count": high_count,
                "shortage_count": shortage_count,
                "worst_priority": worst_item["priority"],
                "worst_category": worst_item["resource_category"],
                "resources": items,
            }
        )

    summaries.sort(
        key=lambda s: (
            PRIORITY_ORDER.get(s["worst_priority"], 99),
            -s["critical_count"],
            -s["avg_shortage_percentage"],
            s["district_name"],
        )
    )
    return summaries


def compute_demand_trend(days_horizon: list[int] | None = None) -> dict[str, Any]:
    """Generate genuine ML-predicted demand trend across recovery days 1..14."""
    days = days_horizon or [1, 2, 3, 5, 7, 10, 12, 14]
    districts = District.query.all()
    if not districts:
        return {"days": [f"Day {d}" for d in days], "series": {}}

    feature_rows: list[dict[str, Any]] = []
    index_keys: list[tuple[str, int]] = []
    for day in days:
        for category in BaseConfig.RESOURCE_CATEGORIES:
            for district in districts:
                feature_rows.append(district.to_feature_dict(category, days_override=day))
                index_keys.append((category, day))

    preds = predict_batch(feature_rows)
    totals: dict[tuple[str, int], float] = defaultdict(float)
    for key, pred in zip(index_keys, preds):
        totals[key] += pred

    series = {
        cat: [round(totals[(cat, d)], 0) for d in days]
        for cat in BaseConfig.RESOURCE_CATEGORIES
    }
    return {
        "days": [f"Day {d}" for d in days],
        "day_numbers": days,
        "series": series,
    }


def get_dashboard_payload() -> dict[str, Any]:
    """Build the complete backend-driven overview dashboard JSON payload."""
    gap_records = get_all_gap_records()
    district_summaries = build_district_summaries(gap_records)
    inventory_entries = ResourceInventory.query.count()
    model_meta = get_model_metadata()

    total_districts = len(district_summaries)
    total_predicted_demand = sum(r["predicted_demand"] for r in gap_records)
    total_available_inventory = sum(r["available_inventory"] for r in gap_records)
    total_shortage = sum(r["shortage_quantity"] for r in gap_records)
    total_surplus = sum(r["surplus_quantity"] for r in gap_records)

    critical_alerts = [r for r in gap_records if r["priority"] == "Critical"]
    high_alerts = [r for r in gap_records if r["priority"] == "High"]
    urgent_districts = [
        d for d in district_summaries if d["worst_priority"] in {"Critical", "High"}
    ]

    # Aggregations by category
    category_summary = []
    for category in BaseConfig.RESOURCE_CATEGORIES:
        cat_rows = [r for r in gap_records if r["resource_category"] == category]
        c_demand = sum(r["predicted_demand"] for r in cat_rows)
        c_avail = sum(r["available_inventory"] for r in cat_rows)
        c_shortage = sum(r["shortage_quantity"] for r in cat_rows)
        c_surplus = sum(r["surplus_quantity"] for r in cat_rows)
        coverage = 100.0 if c_demand <= 0 else round((c_avail / c_demand) * 100.0, 1)
        category_summary.append(
            {
                "category": category,
                "unit": BaseConfig.RESOURCE_UNITS.get(category, "units"),
                "predicted_demand": round(c_demand, 0),
                "available_inventory": round(c_avail, 0),
                "shortage_quantity": round(c_shortage, 0),
                "surplus_quantity": round(c_surplus, 0),
                "coverage_pct": coverage,
                "shortage_pct": 0.0 if c_demand <= 0 else round((c_shortage / c_demand) * 100.0, 1),
            }
        )

    # Priority distribution counts
    priority_counts = {
        label: sum(1 for r in gap_records if r["priority"] == label)
        for label in ("Critical", "High", "Medium", "Low", "Sufficient")
    }

    # District-wise shortage chart (top 10 districts sorted by avg shortage %)
    district_chart = [
        {
            "district": d["district_name"],
            "shortage_pct": d["avg_shortage_percentage"],
            "coverage_pct": d["avg_coverage_percentage"],
            "critical_count": d["critical_count"],
            "total_shortage": round(d["total_shortage"], 0),
            "total_demand": round(d["total_demand"], 0),
            "total_available": round(d["total_available"], 0),
            "worst_priority": d["worst_priority"],
        }
        for d in district_summaries
    ]

    # Critical & High alerts list (top 12 for display)
    alerts = [r for r in gap_records if r["priority"] in {"Critical", "High", "Medium"}][:12]

    trend = compute_demand_trend()

    return {
        "kpis": {
            "total_districts": total_districts,
            "total_resources_tracked": inventory_entries,
            "total_category_slots": len(gap_records),
            "total_predicted_demand": round(total_predicted_demand, 0),
            "total_available_inventory": round(total_available_inventory, 0),
            "total_shortage": round(total_shortage, 0),
            "total_surplus": round(total_surplus, 0),
            "critical_alerts_count": len(critical_alerts),
            "high_alerts_count": len(high_alerts),
            "urgent_districts_count": len(urgent_districts),
        },
        "charts": {
            "category_summary": category_summary,
            "district_comparison": district_chart,
            "priority_distribution": priority_counts,
            "demand_trend": trend,
        },
        "alerts": alerts,
        "model_metrics": model_meta.get("metrics", {}),
        "model_meta": {
            "algorithm": model_meta.get("algorithm", "RandomForestRegressor"),
            "dataset_records": model_meta.get("dataset_records", 0),
            "trained_at": model_meta.get("trained_at"),
        },
        "simulated_notice": BaseConfig.SIMULATED_NOTICE,
    }


def run_and_save_prediction(payload: dict[str, Any], source: str = "manual") -> dict[str, Any]:
    """Validate input payload, invoke ML pipeline, compute gap, and save history."""
    district_name = str(payload.get("district", "")).strip()
    disaster_type = str(payload.get("disaster_type", "")).strip()
    resource_category = str(payload.get("resource_category", "")).strip()

    if not district_name:
        raise ValueError("District is required.")
    if disaster_type not in BaseConfig.DISASTER_TYPES:
        raise ValueError(f"Disaster type must be one of: {', '.join(BaseConfig.DISASTER_TYPES)}.")
    if resource_category not in BaseConfig.RESOURCE_CATEGORIES:
        raise ValueError(
            f"Resource category must be one of: {', '.join(BaseConfig.RESOURCE_CATEGORIES)}."
        )

    try:
        disaster_severity = int(payload.get("disaster_severity", 3))
        affected_population = int(payload.get("affected_population", 0))
        days_since_disaster = int(payload.get("days_since_disaster", 1))
    except (TypeError, ValueError) as exc:
        raise ValueError("Severity, population, and days since disaster must be valid numbers.") from exc

    if not (1 <= disaster_severity <= 5):
        raise ValueError("Disaster severity must be between 1 and 5.")
    if affected_population <= 0 or affected_population > 5_000_000:
        raise ValueError("Affected population must be between 1 and 5,000,000.")
    if not (1 <= days_since_disaster <= 180):
        raise ValueError("Days since disaster must be between 1 and 180.")

    def _parse_float(key: str, default: float, min_val: float, max_val: float) -> float:
        raw = payload.get(key)
        if raw in (None, ""):
            return default
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key.replace('_', ' ').title()} must be a valid number.") from exc
        if not (min_val <= val <= max_val):
            raise ValueError(f"{key.replace('_', ' ').title()} must be between {min_val} and {max_val}.")
        return val

    district_obj = District.query.filter(func.lower(District.name) == district_name.lower()).first()
    default_density = district_obj.population_density if district_obj else 750.0

    population_density = _parse_float("population_density", default_density, 10.0, 50000.0)
    rainfall_mm = _parse_float("rainfall_mm", 45.0, 0.0, 1000.0)
    temperature_c = _parse_float("temperature_c", 28.0, -20.0, 60.0)
    road_accessibility = _parse_float("road_accessibility", 0.75, 0.05, 1.0)

    feature_dict = {
        "district": district_obj.name if district_obj else district_name,
        "disaster_type": disaster_type,
        "disaster_severity": disaster_severity,
        "affected_population": affected_population,
        "population_density": population_density,
        "days_since_disaster": days_since_disaster,
        "rainfall_mm": rainfall_mm,
        "temperature_c": temperature_c,
        "road_accessibility": road_accessibility,
        "resource_category": resource_category,
    }

    predicted_demand = predict_single(feature_dict)

    # Compare predicted demand against existing inventory (NEVER fed into ML model)
    if district_obj is not None:
        available_inv = (
            db.session.query(func.coalesce(func.sum(ResourceInventory.available_quantity), 0.0))
            .filter(
                ResourceInventory.district_id == district_obj.id,
                ResourceInventory.resource_category == resource_category,
            )
            .scalar()
        )
        available_inv = float(available_inv or 0.0)
    else:
        available_inv = 0.0

    # Allow optional simulated what-if inventory override for comparison display only
    if payload.get("compare_inventory") not in (None, ""):
        try:
            override_inv = float(payload["compare_inventory"])
            if override_inv < 0:
                raise ValueError("Available inventory cannot be negative.")
            available_inv = override_inv
        except (TypeError, ValueError) as exc:
            raise ValueError("Comparison inventory must be a non-negative number.") from exc

    gap = compute_gap_analysis(predicted_demand, available_inv)
    unit = BaseConfig.RESOURCE_UNITS[resource_category]

    history = PredictionHistory(
        district_id=district_obj.id if district_obj else None,
        district_name=feature_dict["district"],
        disaster_type=disaster_type,
        disaster_severity=disaster_severity,
        affected_population=affected_population,
        population_density=population_density,
        days_since_disaster=days_since_disaster,
        rainfall_mm=rainfall_mm,
        temperature_c=temperature_c,
        road_accessibility=road_accessibility,
        resource_category=resource_category,
        predicted_demand=gap["predicted_demand"],
        available_inventory=gap["available_inventory"],
        resource_gap=gap["resource_gap"],
        shortage_percentage=gap["shortage_percentage"],
        status=gap["status"],
        priority=gap["priority"],
        unit=unit,
        source=source,
    )
    db.session.add(history)
    db.session.commit()

    return {
        "prediction": history.to_dict(),
        "gap": gap,
        "unit": unit,
        "model_metrics": get_model_metadata().get("metrics", {}),
        "note": (
            "Simulated ML estimate generated by the trained RandomForestRegressor pipeline "
            "using synthetic historical disaster demand data. Inventory stock is NOT used "
            "as a prediction input feature."
        ),
    }
