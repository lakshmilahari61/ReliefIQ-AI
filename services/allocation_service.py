"""Intelligent, stock-constrained resource allocation recommendation engine."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from config import BaseConfig
from models.database_models import District, ResourceAllocation, db
from services.prediction_service import PRIORITY_ORDER, get_all_gap_records


def _build_explanation(
    district_name: str,
    resource_category: str,
    unit: str,
    priority: str,
    shortage_qty: float,
    suggested_alloc: float,
    remaining_shortage: float,
    shortage_pct: float,
    severity: int,
    road_accessibility: float,
    donor_sources: list[str],
) -> str:
    access_note = (
        "Severely constrained road access requires prioritized airlift/staging."
        if road_accessibility < 0.45
        else "Moderate road access; phased ground convoy recommended."
        if road_accessibility < 0.70
        else "Good road accessibility supports rapid dispatch."
    )
    source_note = (
        f"Sourced from transferable surplus in {', '.join(donor_sources)}."
        if donor_sources
        else "No transferable surplus stock currently available in this category."
    )
    if suggested_alloc <= 0:
        return (
            f"{district_name} has a {priority.lower()} {resource_category.lower()} shortage "
            f"of {int(shortage_qty):,} {unit} ({shortage_pct:.1f}% deficit, severity {severity}/5), "
            f"but the current transferable surplus pool is exhausted. External procurement or "
            f"emergency depot replenishment is required. {access_note}"
        )
    if remaining_shortage <= 0:
        return (
            f"Prioritized {district_name} ({priority}, {shortage_pct:.1f}% deficit, severity {severity}/5) "
            f"to fully cover its {int(shortage_qty):,} {unit} gap. {source_note} {access_note}"
        )
    return (
        f"Prioritized {district_name} ({priority}, {shortage_pct:.1f}% deficit, severity {severity}/5) "
        f"with a partial allocation of {int(suggested_alloc):,} {unit} out of {int(shortage_qty):,} {unit} needed, "
        f"leaving {int(remaining_shortage):,} {unit} unfunded for external procurement. {source_note} {access_note}"
    )


def generate_allocation_recommendations(
    category_filter: str | None = None,
    persist: bool = False,
) -> dict[str, Any]:
    """Compute greedy priority-ordered allocations strictly bounded by available surplus stock.

    For each resource category:
    - Transferable Pool = sum of surplus (inventory - predicted demand) from SURPLUS districts.
    - Recipients = SHORTAGE districts ordered by Priority (Critical -> High -> Medium -> Low),
      then Shortage Quantity descending, then Severity descending.
    - Never allocates more than the remaining transferable pool or the district's shortage.
    """
    gap_records = get_all_gap_records(category_filter=category_filter)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in gap_records:
        by_category[row["resource_category"]].append(row)

    recommendations: list[dict[str, Any]] = []
    category_summaries: list[dict[str, Any]] = []

    categories_to_process = (
        [category_filter]
        if category_filter and category_filter in BaseConfig.RESOURCE_CATEGORIES
        else BaseConfig.RESOURCE_CATEGORIES
    )

    for category in categories_to_process:
        rows = by_category.get(category, [])
        unit = BaseConfig.RESOURCE_UNITS.get(category, "units")

        total_inventory = sum(r["available_inventory"] for r in rows)
        total_demand = sum(r["predicted_demand"] for r in rows)
        total_shortage = sum(r["shortage_quantity"] for r in rows)

        # Donors with transferable surplus above their own predicted demand
        donors = [
            {
                "district_name": r["district_name"],
                "remaining_surplus": float(r["surplus_quantity"]),
            }
            for r in rows
            if r["surplus_quantity"] > 0
        ]
        donors.sort(key=lambda d: -d["remaining_surplus"])

        pool_initial = float(sum(d["remaining_surplus"] for d in donors))
        pool_remaining = pool_initial
        total_allocated = 0.0

        # Recipients strictly sorted by priority then shortage severity/quantity
        recipients = [r for r in rows if r["shortage_quantity"] > 0]
        recipients.sort(
            key=lambda r: (
                PRIORITY_ORDER.get(r["priority"], 99),
                -r["shortage_percentage"],
                -r["shortage_quantity"],
                -r["disaster_severity"],
            )
        )

        for rec in recipients:
            shortage_qty = float(rec["shortage_quantity"])
            alloc_qty = min(shortage_qty, pool_remaining)
            alloc_qty = float(round(max(0.0, alloc_qty), 0))
            if alloc_qty > pool_remaining:
                alloc_qty = float(pool_remaining)

            # Match allocation to specific donor surplus districts for traceability
            to_draw = alloc_qty
            used_sources: list[str] = []
            for donor in donors:
                if to_draw <= 0:
                    break
                if donor["remaining_surplus"] <= 0:
                    continue
                take = min(to_draw, donor["remaining_surplus"])
                donor["remaining_surplus"] -= take
                to_draw -= take
                used_sources.append(f"{donor['district_name']} ({int(round(take)):,})")

            pool_remaining = max(0.0, pool_remaining - alloc_qty)
            total_allocated += alloc_qty
            remaining_shortage = max(0.0, shortage_qty - alloc_qty)

            explanation = _build_explanation(
                district_name=rec["district_name"],
                resource_category=category,
                unit=unit,
                priority=rec["priority"],
                shortage_qty=shortage_qty,
                suggested_alloc=alloc_qty,
                remaining_shortage=remaining_shortage,
                shortage_pct=rec["shortage_percentage"],
                severity=rec["disaster_severity"],
                road_accessibility=rec["road_accessibility"],
                donor_sources=used_sources,
            )

            source_summary = ", ".join(used_sources) if used_sources else "External procurement needed"
            recommendations.append(
                {
                    "district_id": rec["district_id"],
                    "district_name": rec["district_name"],
                    "district_code": rec["district_code"],
                    "disaster_type": rec["disaster_type"],
                    "disaster_severity": rec["disaster_severity"],
                    "road_accessibility": rec["road_accessibility"],
                    "resource_category": category,
                    "unit": unit,
                    "required_quantity": round(shortage_qty, 0),
                    "total_district_demand": round(rec["predicted_demand"], 0),
                    "district_on_hand": round(rec["available_inventory"], 0),
                    "available_quantity": round(pool_initial, 0),
                    "suggested_allocation": round(alloc_qty, 0),
                    "remaining_shortage": round(remaining_shortage, 0),
                    "shortage_percentage": rec["shortage_percentage"],
                    "priority": rec["priority"],
                    "source_summary": source_summary,
                    "explanation": explanation,
                    "fulfillment_pct": 100.0
                    if shortage_qty <= 0
                    else round((alloc_qty / shortage_qty) * 100.0, 1),
                    "status": "Recommended" if alloc_qty > 0 else "Unfunded",
                }
            )

        category_summaries.append(
            {
                "category": category,
                "unit": unit,
                "total_demand": round(total_demand, 0),
                "total_inventory": round(total_inventory, 0),
                "total_shortage": round(total_shortage, 0),
                "transferable_surplus_pool": round(pool_initial, 0),
                "total_allocated": round(total_allocated, 0),
                "pool_remaining": round(pool_remaining, 0),
                "unmet_shortage": round(max(0.0, total_shortage - total_allocated), 0),
                "donor_districts_count": sum(1 for r in rows if r["surplus_quantity"] > 0),
                "recipient_districts_count": len(recipients),
            }
        )

    recommendations.sort(
        key=lambda r: (
            PRIORITY_ORDER.get(r["priority"], 99),
            -r["shortage_percentage"],
            -r["suggested_allocation"],
        )
    )

    if persist:
        ResourceAllocation.query.filter_by(status="Recommended").delete()
        saved_count = 0
        for rec in recommendations:
            district_exists = db.session.get(District, rec["district_id"])
            if not district_exists:
                continue
            entry = ResourceAllocation(
                district_id=rec["district_id"],
                resource_category=rec["resource_category"],
                unit=rec["unit"],
                required_quantity=rec["required_quantity"],
                available_quantity=rec["available_quantity"],
                suggested_allocation=rec["suggested_allocation"],
                remaining_shortage=rec["remaining_shortage"],
                priority=rec["priority"],
                source_summary=rec["source_summary"][:255],
                explanation=rec["explanation"],
                status="Approved" if rec["suggested_allocation"] > 0 else "Unfunded",
            )
            db.session.add(entry)
            saved_count += 1
        db.session.commit()
    else:
        saved_count = 0

    return {
        "recommendations": recommendations,
        "category_summaries": category_summaries,
        "totals": {
            "total_recommendations": len(recommendations),
            "fully_covered": sum(1 for r in recommendations if r["remaining_shortage"] <= 0),
            "partially_covered": sum(
                1 for r in recommendations if r["suggested_allocation"] > 0 and r["remaining_shortage"] > 0
            ),
            "unfunded": sum(1 for r in recommendations if r["suggested_allocation"] <= 0),
            "saved_count": saved_count,
        },
        "disclaimer": (
            "Simulated Planning Assistance: Allocation recommendations redistribute synthetic "
            "surplus inventory by priority tier and must not be treated as real emergency dispatch orders."
        ),
    }
