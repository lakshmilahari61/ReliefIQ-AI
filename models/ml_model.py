"""Machine learning pipeline for ReliefIQ AI resource demand prediction.

Uses Scikit-learn RandomForestRegressor wrapped in a preprocessing Pipeline
(SimpleImputer + StandardScaler for numerical features, SimpleImputer +
OneHotEncoder for categorical features) and TransformedTargetRegressor with
log1p/expm1 so both high-volume (Drinking Water) and lower-volume (Medicine)
categories receive balanced prediction accuracy.

NO DATA LEAKAGE: Inventory stock levels are strictly excluded from features.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import BaseConfig
from data.generate_dataset import (
    DISTRICT_DENSITY_MAP,
    generate_historical_dataset,
)

CATEGORICAL_FEATURES = [
    "district",
    "disaster_type",
    "resource_category",
]

NUMERICAL_FEATURES = [
    "disaster_severity",
    "affected_population",
    "population_density",
    "days_since_disaster",
    "rainfall_mm",
    "temperature_c",
    "road_accessibility",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_COLUMN = "historical_resource_demand"

_FRIENDLY_FEATURE_NAMES = {
    "district": "District",
    "disaster_type": "Disaster Type",
    "resource_category": "Resource Category",
    "disaster_severity": "Disaster Severity",
    "affected_population": "Affected Population",
    "population_density": "Population Density",
    "days_since_disaster": "Days Since Disaster",
    "rainfall_mm": "Rainfall (mm)",
    "temperature_c": "Temperature (°C)",
    "road_accessibility": "Road Accessibility",
}

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: Any | None = None
_CACHED_METADATA: dict[str, Any] | None = None


def build_training_pipeline(
    n_estimators: int = 250,
    max_depth: int | None = 24,
    min_samples_leaf: int = 1,
    random_state: int = 42,
) -> TransformedTargetRegressor:
    """Build the full preprocessing + RandomForestRegressor pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    rf_regressor = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=0.8,
        n_jobs=-1,
        random_state=random_state,
    )

    # Full end-to-end pipeline inside TransformedTargetRegressor so training
    # and inference always apply identical preprocessing and log inverse.
    inner_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", rf_regressor),
        ]
    )

    return TransformedTargetRegressor(
        regressor=inner_pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def _aggregate_feature_importances(fitted_model: TransformedTargetRegressor) -> list[dict[str, Any]]:
    """Collapse one-hot encoded importances back to original input features."""
    inner_pipeline: Pipeline = fitted_model.regressor_
    preprocessor: ColumnTransformer = inner_pipeline.named_steps["preprocessor"]
    rf: RandomForestRegressor = inner_pipeline.named_steps["regressor"]

    importances = rf.feature_importances_
    raw_names = preprocessor.get_feature_names_out()

    grouped: dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    for raw_name, weight in zip(raw_names, importances):
        if raw_name.startswith("num__"):
            base_name = raw_name.removeprefix("num__")
            grouped[base_name] = grouped.get(base_name, 0.0) + float(weight)
        elif raw_name.startswith("cat__"):
            encoded = raw_name.removeprefix("cat__")
            matched = next(
                (cat for cat in CATEGORICAL_FEATURES if encoded.startswith(f"{cat}_")),
                encoded,
            )
            grouped[matched] = grouped.get(matched, 0.0) + float(weight)

    total = sum(grouped.values()) or 1.0
    result = [
        {
            "feature": key,
            "label": _FRIENDLY_FEATURE_NAMES.get(key, key),
            "importance": round((val / total) * 100.0, 2),
        }
        for key, val in grouped.items()
    ]
    result.sort(key=lambda item: item["importance"], reverse=True)
    return result


def train_and_save_model(
    dataset_path: Path | None = None,
    model_path: Path | None = None,
    metadata_path: Path | None = None,
    force_regenerate_data: bool = False,
    n_records: int = 1600,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Generate dataset if missing, train RF model, evaluate honestly, save artifacts."""
    global _CACHED_MODEL, _CACHED_METADATA

    dataset_file = Path(dataset_path or BaseConfig.DATASET_PATH)
    model_file = Path(model_path or BaseConfig.MODEL_PATH)
    meta_file = Path(metadata_path or BaseConfig.MODEL_METADATA_PATH)

    if force_regenerate_data or not dataset_file.exists():
        df = generate_historical_dataset(
            output_path=dataset_file, n_records=n_records, seed=random_state
        )
    else:
        df = pd.read_csv(dataset_file)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(float).copy()

    # Stratify split by resource_category so every resource type is fairly represented
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=X["resource_category"],
    )

    model = build_training_pipeline(random_state=random_state)
    model.fit(X_train, y_train)

    y_pred = np.maximum(0.0, model.predict(X_test))

    overall_mae = float(mean_absolute_error(y_test, y_pred))
    overall_rmse = float(root_mean_squared_error(y_test, y_pred))
    overall_r2 = float(r2_score(y_test, y_pred))

    # 5-fold CV R² on the full dataset for generalization confidence
    cv_scores = cross_val_score(
        build_training_pipeline(n_estimators=120, random_state=random_state),
        X,
        y,
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )

    # Honest per-category evaluation on held-out test set
    per_category: dict[str, dict[str, float | int]] = {}
    test_eval = X_test.copy()
    test_eval["y_true"] = y_test.values
    test_eval["y_pred"] = y_pred
    for category, group in test_eval.groupby("resource_category"):
        per_category[str(category)] = {
            "count": int(len(group)),
            "mae": round(float(mean_absolute_error(group["y_true"], group["y_pred"])), 2),
            "rmse": round(float(root_mean_squared_error(group["y_true"], group["y_pred"])), 2),
            "r2": round(float(r2_score(group["y_true"], group["y_pred"])), 4),
            "unit": BaseConfig.RESOURCE_UNITS.get(str(category), "units"),
        }

    missing_summary = {col: int(df[col].isna().sum()) for col in FEATURE_COLUMNS if df[col].isna().sum() > 0}

    metadata: dict[str, Any] = {
        "model_name": "ReliefIQ Demand Predictor",
        "algorithm": "RandomForestRegressor (with Log1p Target Transform)",
        "pipeline_steps": [
            "Numerical: SimpleImputer(median) + StandardScaler",
            "Categorical: SimpleImputer(most_frequent) + OneHotEncoder(handle_unknown='ignore')",
            "Model: RandomForestRegressor(n_estimators=250, max_depth=24, max_features=0.8)",
            "Target Transform: TransformedTargetRegressor(log1p / expm1)",
        ],
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "data_leakage_note": "Inventory stock quantities are strictly excluded from model input features.",
        "dataset_records": int(len(df)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "test_split_ratio": test_size,
        "missing_values_handled": missing_summary,
        "metrics": {
            "mae": round(overall_mae, 2),
            "rmse": round(overall_rmse, 2),
            "r2": round(overall_r2, 4),
            "cv_r2_mean": round(float(cv_scores.mean()), 4),
            "cv_r2_std": round(float(cv_scores.std()), 4),
        },
        "per_category_metrics": per_category,
        "feature_importances": _aggregate_feature_importances(model),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "model_file": model_file.name,
        "dataset_file": dataset_file.name,
        "simulated_disclaimer": (
            "Metrics reflect performance on a held-out split of synthetic historical data "
            "and do not guarantee real-world emergency demand accuracy."
        ),
    }

    model_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_file)
    meta_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    with _MODEL_LOCK:
        _CACHED_MODEL = model
        _CACHED_METADATA = metadata

    return metadata


def ensure_model_trained() -> dict[str, Any]:
    """Load model metadata if artifacts exist; otherwise train once."""
    model_file = Path(BaseConfig.MODEL_PATH)
    meta_file = Path(BaseConfig.MODEL_METADATA_PATH)
    if model_file.exists() and meta_file.exists():
        return get_model_metadata()
    return train_and_save_model()


def load_model() -> Any:
    """Load persisted joblib pipeline once and cache it in memory."""
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL

    with _MODEL_LOCK:
        if _CACHED_MODEL is not None:
            return _CACHED_MODEL
        model_file = Path(BaseConfig.MODEL_PATH)
        if not model_file.exists():
            train_and_save_model()
        else:
            _CACHED_MODEL = joblib.load(model_file)
    return _CACHED_MODEL


def get_model_metadata() -> dict[str, Any]:
    """Return persisted model metadata without retraining."""
    global _CACHED_METADATA
    if _CACHED_METADATA is not None:
        return _CACHED_METADATA

    with _MODEL_LOCK:
        if _CACHED_METADATA is not None:
            return _CACHED_METADATA
        meta_file = Path(BaseConfig.MODEL_METADATA_PATH)
        if not meta_file.exists() or not Path(BaseConfig.MODEL_PATH).exists():
            return train_and_save_model()
        _CACHED_METADATA = json.loads(meta_file.read_text(encoding="utf-8"))
    return _CACHED_METADATA


def prepare_feature_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Format incoming dicts into a clean feature DataFrame matching training schema."""
    normalized: list[dict[str, Any]] = []
    for rec in records:
        district = str(rec.get("district", "")).strip()
        density_val = rec.get("population_density")
        if density_val is None or density_val == "":
            density_val = DISTRICT_DENSITY_MAP.get(district, 750.0)
        normalized.append(
            {
                "district": district,
                "disaster_type": str(rec.get("disaster_type", "")).strip(),
                "resource_category": str(rec.get("resource_category", "")).strip(),
                "disaster_severity": float(rec["disaster_severity"]),
                "affected_population": float(rec["affected_population"]),
                "population_density": float(density_val),
                "days_since_disaster": float(rec["days_since_disaster"]),
                "rainfall_mm": float(rec["rainfall_mm"]) if rec.get("rainfall_mm") not in (None, "") else np.nan,
                "temperature_c": float(rec["temperature_c"]) if rec.get("temperature_c") not in (None, "") else np.nan,
                "road_accessibility": (
                    float(rec["road_accessibility"])
                    if rec.get("road_accessibility") not in (None, "")
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(normalized)[FEATURE_COLUMNS]


def predict_batch(records: list[dict[str, Any]]) -> list[float]:
    """Run batch inference using the saved preprocessing + RandomForest pipeline."""
    if not records:
        return []
    model = load_model()
    frame = prepare_feature_frame(records)
    preds = model.predict(frame)
    return [float(round(max(0.0, float(p)), 0)) for p in preds]


def predict_single(features: dict[str, Any]) -> float:
    """Run single-record inference using the saved pipeline."""
    return predict_batch([features])[0]


if __name__ == "__main__":
    info = train_and_save_model(force_regenerate_data=True)
    print("Trained ReliefIQ AI Random Forest model:")
    print(json.dumps(info["metrics"], indent=2))
    print("Per-category test metrics:")
    print(json.dumps(info["per_category_metrics"], indent=2))
