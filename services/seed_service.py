"""Database seed service creating rich, realistic synthetic demonstration data.

Immediately populates 10 fictional districts, multi-category warehouse inventory
engineered to demonstrate Critical, High, Medium, Low, Sufficient, and Surplus
conditions based on ACTUAL ML model predictions (not hardcoded gaps).
"""
from __future__ import annotations

from typing import Any

from config import BaseConfig
from data.generate_dataset import DISTRICT_PROFILES
from models.database_models import (
    AppSetting,
    District,
    PredictionHistory,
    ResourceAllocation,
    ResourceInventory,
    db,
)
from models.ml_model import ensure_model_trained, predict_batch
from services.prediction_service import compute_gap_analysis

# Active disaster scenarios for 10 fictional demonstration districts
DEMO_DISTRICTS: list[dict[str, Any]] = [
    {
        "name": "Coastal Bay",
        "disaster_type": "Cyclone",
        "disaster_severity": 5,
        "affected_population": 34500,
        "days_since_disaster": 2,
        "rainfall_mm": 215.0,
        "temperature_c": 26.5,
        "road_accessibility": 0.34,
        "inventory_ratios": {"Food": 0.34, "Drinking Water": 0.28, "Medicine": 0.42, "Emergency Kits": 0.31},
    },
    {
        "name": "Riverbend Delta",
        "disaster_type": "Flood",
        "disaster_severity": 5,
        "affected_population": 28400,
        "days_since_disaster": 3,
        "rainfall_mm": 248.0,
        "temperature_c": 27.2,
        "road_accessibility": 0.41,
        "inventory_ratios": {"Food": 0.46, "Drinking Water": 0.38, "Medicine": 0.35, "Emergency Kits": 0.56},
    },
    {
        "name": "Northridge Valley",
        "disaster_type": "Earthquake",
        "disaster_severity": 4,
        "affected_population": 19200,
        "days_since_disaster": 2,
        "rainfall_mm": 18.0,
        "temperature_c": 22.4,
        "road_accessibility": 0.48,
        "inventory_ratios": {"Food": 0.62, "Drinking Water": 0.58, "Medicine": 0.41, "Emergency Kits": 0.44},
    },
    {
        "name": "Eastport Basin",
        "disaster_type": "Cyclone",
        "disaster_severity": 4,
        "affected_population": 25800,
        "days_since_disaster": 5,
        "rainfall_mm": 142.0,
        "temperature_c": 28.0,
        "road_accessibility": 0.61,
        "inventory_ratios": {"Food": 0.78, "Drinking Water": 0.66, "Medicine": 0.72, "Emergency Kits": 0.63},
    },
    {
        "name": "Highland Crest",
        "disaster_type": "Landslide",
        "disaster_severity": 4,
        "affected_population": 11600,
        "days_since_disaster": 4,
        "rainfall_mm": 186.0,
        "temperature_c": 19.8,
        "road_accessibility": 0.29,
        "inventory_ratios": {"Food": 0.64, "Drinking Water": 0.85, "Medicine": 0.54, "Emergency Kits": 0.47},
    },
    {
        "name": "Suncrest Plains",
        "disaster_type": "Drought",
        "disaster_severity": 3,
        "affected_population": 16400,
        "days_since_disaster": 14,
        "rainfall_mm": 4.2,
        "temperature_c": 37.8,
        "road_accessibility": 0.90,
        "inventory_ratios": {"Food": 0.88, "Drinking Water": 0.49, "Medicine": 1.18, "Emergency Kits": 1.45},
    },
    {
        "name": "Meadowbrook Flats",
        "disaster_type": "Flood",
        "disaster_severity": 3,
        "affected_population": 14200,
        "days_since_disaster": 7,
        "rainfall_mm": 98.0,
        "temperature_c": 26.8,
        "road_accessibility": 0.74,
        "inventory_ratios": {"Food": 1.24, "Drinking Water": 1.15, "Medicine": 0.93, "Emergency Kits": 1.08},
    },
    {
        "name": "Harborview Point",
        "disaster_type": "Heatwave",
        "disaster_severity": 3,
        "affected_population": 17500,
        "days_since_disaster": 6,
        "rainfall_mm": 2.0,
        "temperature_c": 41.2,
        "road_accessibility": 0.92,
        "inventory_ratios": {"Food": 1.55, "Drinking Water": 0.68, "Medicine": 0.84, "Emergency Kits": 1.62},
    },
    {
        "name": "Pinewood Hills",
        "disaster_type": "Landslide",
        "disaster_severity": 2,
        "affected_population": 7800,
        "days_since_disaster": 9,
        "rainfall_mm": 64.0,
        "temperature_c": 21.5,
        "road_accessibility": 0.78,
        "inventory_ratios": {"Food": 1.78, "Drinking Water": 1.65, "Medicine": 1.52, "Emergency Kits": 1.85},
    },
    {
        "name": "Ironstone Ridge",
        "disaster_type": "Drought",
        "disaster_severity": 2,
        "affected_population": 6400,
        "days_since_disaster": 18,
        "rainfall_mm": 6.0,
        "temperature_c": 34.4,
        "road_accessibility": 0.94,
        "inventory_ratios": {"Food": 2.05, "Drinking Water": 1.92, "Medicine": 1.88, "Emergency Kits": 2.15},
    },
]

_WAREHOUSE_LABELS = {
    "Food": "Regional Food Grain Store",
    "Drinking Water": "Municipal Water Reserve",
    "Medicine": "Emergency Medical Depot",
    "Emergency Kits": "Civil Defense Shelter Hub",
}


def seed_default_settings() -> None:
    defaults = [
        ("organization_name", "ReliefIQ National Recovery Simulation", "Organization display title"),
        ("demo_mode", "true", "Indicates synthetic demonstration data banner is active"),
        ("critical_threshold_pct", "50", "Shortage percentage threshold for Critical priority"),
        ("high_threshold_pct", "30", "Shortage percentage threshold for High priority"),
        ("medium_threshold_pct", "10", "Shortage percentage threshold for Medium priority"),
        ("default_region", "Simulated Recovery Zone A", "Default operating region label"),
    ]
    for key, val, desc in defaults:
        if db.session.get(AppSetting, key) is None:
            db.session.add(AppSetting(key=key, value=val, description=desc))
    db.session.commit()


def seed_demo_data(force_reset: bool = False) -> dict[str, int]:
    """Seed districts, ML-calibrated inventory stocks, and sample prediction history."""
    ensure_model_trained()
    seed_default_settings()

    if force_reset:
        ResourceAllocation.query.delete()
        PredictionHistory.query.delete()
        ResourceInventory.query.delete()
        District.query.delete()
        db.session.commit()

    if District.query.count() > 0:
        return {
            "districts": District.query.count(),
            "inventory_entries": ResourceInventory.query.count(),
            "predictions": PredictionHistory.query.count(),
        }

    profile_map = {p["name"]: p for p in DISTRICT_PROFILES}
    created_districts: list[tuple[District, dict[str, float]]] = []

    for spec in DEMO_DISTRICTS:
        prof = profile_map[spec["name"]]
        district = District(
            name=spec["name"],
            code=prof["code"],
            region=prof["region"],
            disaster_type=spec["disaster_type"],
            disaster_severity=spec["disaster_severity"],
            affected_population=spec["affected_population"],
            population_density=prof["population_density"],
            days_since_disaster=spec["days_since_disaster"],
            rainfall_mm=spec["rainfall_mm"],
            temperature_c=spec["temperature_c"],
            road_accessibility=spec["road_accessibility"],
            is_simulated=True,
        )
        db.session.add(district)
        created_districts.append((district, spec["inventory_ratios"]))

    db.session.flush()  # Assign IDs before creating foreign keys

    # Predict baseline demand using the genuine trained Random Forest model so our
    # synthetic starting inventory demonstrates the full spectrum of shortages/surpluses.
    feature_rows = []
    pair_meta = []
    for district, ratios in created_districts:
        for category in BaseConfig.RESOURCE_CATEGORIES:
            feature_rows.append(district.to_feature_dict(category))
            pair_meta.append((district, category, ratios[category]))

    predicted_demands = predict_batch(feature_rows)

    for (district, category, ratio), predicted in zip(pair_meta, predicted_demands):
        # Round nicely to nearest 50 or 10 for realistic warehouse stock counts
        raw_qty = max(0.0, predicted * ratio)
        step = 100.0 if raw_qty >= 2000 else 25.0 if raw_qty >= 300 else 10.0
        stock_qty = round(raw_qty / step) * step

        unit = BaseConfig.RESOURCE_UNITS[category]
        inv = ResourceInventory(
            district_id=district.id,
            resource_category=category,
            available_quantity=stock_qty,
            unit=unit,
            warehouse_name=f"{district.code} {_WAREHOUSE_LABELS[category]}",
            notes="Simulated opening stock for demonstration.",
        )
        db.session.add(inv)

        gap = compute_gap_analysis(predicted, stock_qty)
        # Seed a compact initial prediction log for the most urgent districts + representative samples
        if district.disaster_severity >= 4 or (district.name == "Suncrest Plains" and category == "Drinking Water"):
            db.session.add(
                PredictionHistory(
                    district_id=district.id,
                    district_name=district.name,
                    disaster_type=district.disaster_type,
                    disaster_severity=district.disaster_severity,
                    affected_population=district.affected_population,
                    population_density=district.population_density,
                    days_since_disaster=district.days_since_disaster,
                    rainfall_mm=district.rainfall_mm,
                    temperature_c=district.temperature_c,
                    road_accessibility=district.road_accessibility,
                    resource_category=category,
                    predicted_demand=gap["predicted_demand"],
                    available_inventory=gap["available_inventory"],
                    resource_gap=gap["resource_gap"],
                    shortage_percentage=gap["shortage_percentage"],
                    status=gap["status"],
                    priority=gap["priority"],
                    unit=unit,
                    source="baseline_seed",
                )
            )

    db.session.commit()
    return {
        "districts": District.query.count(),
        "inventory_entries": ResourceInventory.query.count(),
        "predictions": PredictionHistory.query.count(),
    }
