"""Reproducible synthetic historical disaster demand dataset generator.

IMPORTANT:
All districts, weather values, population counts, and historical resource
demands produced by this script are SYNTHETIC DEMONSTRATION DATA designed for
the Hackday 2.0 (DIS05) hackathon prototype. They must not be used for real
emergency operations or life-safety planning.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 10 fictional demonstration districts with realistic baseline densities & profiles
DISTRICT_PROFILES: list[dict[str, Any]] = [
    {
        "name": "Coastal Bay",
        "code": "CB-01",
        "region": "Southern Coast",
        "population_density": 1480.0,
        "typical_disasters": ["Cyclone", "Flood"],
    },
    {
        "name": "Northridge Valley",
        "code": "NV-02",
        "region": "Northern Foothills",
        "population_density": 620.0,
        "typical_disasters": ["Landslide", "Earthquake", "Flood"],
    },
    {
        "name": "Riverbend Delta",
        "code": "RD-03",
        "region": "Eastern Delta",
        "population_density": 1240.0,
        "typical_disasters": ["Flood", "Cyclone"],
    },
    {
        "name": "Highland Crest",
        "code": "HC-04",
        "region": "Alpine Zone",
        "population_density": 310.0,
        "typical_disasters": ["Landslide", "Earthquake"],
    },
    {
        "name": "Eastport Basin",
        "code": "EB-05",
        "region": "Harbor Corridor",
        "population_density": 1820.0,
        "typical_disasters": ["Cyclone", "Flood", "Heatwave"],
    },
    {
        "name": "Suncrest Plains",
        "code": "SP-06",
        "region": "Central Plains",
        "population_density": 490.0,
        "typical_disasters": ["Drought", "Heatwave"],
    },
    {
        "name": "Pinewood Hills",
        "code": "PH-07",
        "region": "Western Uplands",
        "population_density": 410.0,
        "typical_disasters": ["Landslide", "Earthquake", "Drought"],
    },
    {
        "name": "Meadowbrook Flats",
        "code": "MF-08",
        "region": "Midland Valley",
        "population_density": 870.0,
        "typical_disasters": ["Flood", "Heatwave"],
    },
    {
        "name": "Harborview Point",
        "code": "HP-09",
        "region": "Peninsula Belt",
        "population_density": 1650.0,
        "typical_disasters": ["Cyclone", "Earthquake"],
    },
    {
        "name": "Ironstone Ridge",
        "code": "IR-10",
        "region": "Arid Plateau",
        "population_density": 275.0,
        "typical_disasters": ["Drought", "Heatwave", "Earthquake"],
    },
]

DISTRICT_NAMES = [d["name"] for d in DISTRICT_PROFILES]
DISTRICT_DENSITY_MAP = {d["name"]: d["population_density"] for d in DISTRICT_PROFILES}

DISASTER_TYPES = [
    "Flood",
    "Cyclone",
    "Earthquake",
    "Landslide",
    "Drought",
    "Heatwave",
]

RESOURCE_CATEGORIES = [
    "Food",
    "Drinking Water",
    "Medicine",
    "Emergency Kits",
]

# Base per-affected-person demand units for a recovery planning window
_CATEGORY_BASE_PER_PERSON = {
    "Food": 1.65,            # meal packs
    "Drinking Water": 3.80,  # liters
    "Medicine": 0.16,        # medical kits
    "Emergency Kits": 0.22,  # kits
}

# Domain multipliers capturing disaster-specific resource pressure
_DISASTER_CATEGORY_MULTIPLIER = {
    "Flood": {"Food": 1.18, "Drinking Water": 1.32, "Medicine": 1.36, "Emergency Kits": 1.24},
    "Cyclone": {"Food": 1.26, "Drinking Water": 1.22, "Medicine": 1.25, "Emergency Kits": 1.48},
    "Earthquake": {"Food": 1.20, "Drinking Water": 1.18, "Medicine": 1.56, "Emergency Kits": 1.52},
    "Landslide": {"Food": 1.14, "Drinking Water": 1.08, "Medicine": 1.30, "Emergency Kits": 1.34},
    "Drought": {"Food": 1.34, "Drinking Water": 1.62, "Medicine": 0.96, "Emergency Kits": 0.72},
    "Heatwave": {"Food": 0.94, "Drinking Water": 1.54, "Medicine": 1.22, "Emergency Kits": 0.68},
}


def compute_synthetic_demand_signal(
    disaster_type: str,
    disaster_severity: int,
    affected_population: float,
    population_density: float,
    days_since_disaster: int,
    rainfall_mm: float,
    temperature_c: float,
    road_accessibility: float,
    resource_category: str,
) -> float:
    """Deterministic underlying demand signal used to synthesize historical records."""
    base = _CATEGORY_BASE_PER_PERSON[resource_category]
    disaster_mult = _DISASTER_CATEGORY_MULTIPLIER[disaster_type][resource_category]

    # Severity drives non-linear escalation (1 -> 0.78x, 3 -> 1.15x, 5 -> 1.62x)
    severity_mult = 0.62 + 0.16 * disaster_severity + 0.008 * (disaster_severity ** 2)

    # Recovery curve depends on resource category and days since disaster
    day = max(1, min(30, days_since_disaster))
    if resource_category == "Emergency Kits":
        # Peaks immediately post-disaster then tapers as shelters stabilize
        time_mult = 1.45 * np.exp(-0.075 * (day - 1)) + 0.35
    elif resource_category == "Medicine":
        # Peaks around days 4-8 due to secondary injuries and waterborne illness
        time_mult = 0.85 + 0.55 * np.exp(-((day - 5.5) ** 2) / 34.0)
    elif resource_category == "Drinking Water":
        # Remains elevated throughout acute response with mild decline
        time_mult = 1.22 - 0.014 * (day - 1)
    else:  # Food
        time_mult = 1.18 - 0.011 * (day - 1) + 0.08 * np.sin(min(day, 14) / 5.0)

    # Weather effects
    if resource_category == "Drinking Water":
        weather_mult = 1.0 + max(0.0, temperature_c - 26.0) * 0.022 + (rainfall_mm / 1000.0) * 0.18
    elif resource_category == "Medicine":
        weather_mult = 1.0 + (rainfall_mm / 420.0) * 0.32 + max(0.0, temperature_c - 32.0) * 0.018
    elif resource_category == "Emergency Kits":
        weather_mult = 1.0 + (rainfall_mm / 500.0) * 0.25
    else:
        weather_mult = 1.0 + (rainfall_mm / 900.0) * 0.12 + max(0.0, temperature_c - 34.0) * 0.008

    # High density slightly raises distribution pressure & outbreak risk
    density_mult = 0.94 + min(population_density, 2500.0) / 14000.0

    # Poor road accessibility adds small safety buffer demand due to supply delays
    access_mult = 1.0 + (1.0 - np.clip(road_accessibility, 0.15, 1.0)) * 0.18

    raw = (
        affected_population
        * base
        * disaster_mult
        * severity_mult
        * time_mult
        * weather_mult
        * density_mult
        * access_mult
    )
    return float(max(20.0, raw))


def generate_historical_dataset(
    output_path: str | Path | None = None,
    n_records: int = 1600,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible synthetic historical dataset and optionally save CSV."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    for i in range(n_records):
        profile = DISTRICT_PROFILES[int(rng.integers(0, len(DISTRICT_PROFILES)))]
        district = profile["name"]

        # Favor typical disasters 70% of the time for realism while keeping full coverage
        if rng.random() < 0.70:
            disaster_type = str(rng.choice(profile["typical_disasters"]))
        else:
            disaster_type = str(rng.choice(DISASTER_TYPES))

        disaster_severity = int(rng.choice([1, 2, 3, 4, 5], p=[0.12, 0.20, 0.28, 0.25, 0.15]))
        # Affected population correlates with density and severity
        pop_base = rng.uniform(2200, 14000) * (0.6 + 0.52 * disaster_severity)
        density_factor = 0.75 + (profile["population_density"] / 2600.0)
        affected_population = int(np.clip(pop_base * density_factor, 1500, 68000))
        population_density = round(
            float(np.clip(profile["population_density"] * rng.normal(1.0, 0.08), 180, 2600)), 1
        )
        days_since_disaster = int(rng.integers(1, 31))

        # Disaster-conditioned weather distributions
        if disaster_type in {"Flood", "Cyclone", "Landslide"}:
            rainfall_mm = round(float(np.clip(rng.gamma(shape=3.4, scale=36.0) + 18 * disaster_severity, 5, 380)), 1)
            temperature_c = round(float(np.clip(rng.normal(26.5, 4.2), 14, 38)), 1)
        elif disaster_type == "Drought":
            rainfall_mm = round(float(np.clip(rng.exponential(8.0), 0, 45)), 1)
            temperature_c = round(float(np.clip(rng.normal(35.0, 3.8), 24, 46)), 1)
        elif disaster_type == "Heatwave":
            rainfall_mm = round(float(np.clip(rng.exponential(4.5), 0, 28)), 1)
            temperature_c = round(float(np.clip(rng.normal(39.2, 3.0), 30, 48)), 1)
        else:  # Earthquake
            rainfall_mm = round(float(np.clip(rng.gamma(shape=1.6, scale=18.0), 0, 160)), 1)
            temperature_c = round(float(np.clip(rng.normal(24.0, 5.5), 10, 37)), 1)

        # Road accessibility degrades with higher severity and heavy rain / seismic damage
        base_access = 0.96 - 0.11 * disaster_severity - (rainfall_mm / 1400.0)
        if disaster_type in {"Earthquake", "Landslide"}:
            base_access -= 0.09
        road_accessibility = round(float(np.clip(base_access + rng.normal(0.0, 0.07), 0.20, 1.00)), 2)

        resource_category = str(rng.choice(RESOURCE_CATEGORIES))
        signal = compute_synthetic_demand_signal(
            disaster_type=disaster_type,
            disaster_severity=disaster_severity,
            affected_population=affected_population,
            population_density=population_density,
            days_since_disaster=days_since_disaster,
            rainfall_mm=rainfall_mm,
            temperature_c=temperature_c,
            road_accessibility=road_accessibility,
            resource_category=resource_category,
        )

        # Add realistic multiplicative noise (~8.5%)
        noise_factor = float(np.clip(rng.lognormal(mean=0.0, sigma=0.085), 0.72, 1.38))
        historical_demand = int(round(max(20.0, signal * noise_factor)))

        rows.append(
            {
                "record_id": f"HIST-{i + 1:04d}",
                "district": district,
                "disaster_type": disaster_type,
                "disaster_severity": disaster_severity,
                "affected_population": affected_population,
                "population_density": population_density,
                "days_since_disaster": days_since_disaster,
                "rainfall_mm": rainfall_mm,
                "temperature_c": temperature_c,
                "road_accessibility": road_accessibility,
                "resource_category": resource_category,
                "historical_resource_demand": historical_demand,
            }
        )

    df = pd.DataFrame(rows)

    # Inject small realistic missingness (~1.5%) in numeric sensor features so
    # the sklearn SimpleImputer pipeline is genuinely exercised during training.
    for col in ("rainfall_mm", "temperature_c", "population_density", "road_accessibility"):
        missing_idx = rng.choice(df.index, size=max(1, int(0.015 * len(df))), replace=False)
        df.loc[missing_idx, col] = np.nan

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "historical_disaster_demand.csv"
    dataset = generate_historical_dataset(output_path=default_out)
    print(f"Generated {len(dataset)} synthetic records at: {default_out}")
    print(dataset.head(5).to_string(index=False))
