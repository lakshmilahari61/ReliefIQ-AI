"""Application configuration for ReliefIQ AI."""
from __future__ import annotations

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAINED_MODELS_DIR = BASE_DIR / "trained_models"
INSTANCE_DIR = BASE_DIR / "instance"

for _directory in (DATA_DIR, TRAINED_MODELS_DIR, INSTANCE_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


def _normalize_database_url(raw_url: str | None) -> str:
    """Normalize Render-style postgres:// URLs for SQLAlchemy 2.x."""
    if not raw_url:
        return f"sqlite:///{(INSTANCE_DIR / 'reliefiq.db').as_posix()}"
    if raw_url.startswith("postgres://"):
        return raw_url.replace("postgres://", "postgresql://", 1)
    return raw_url


def _resolve_secret_key() -> str:
    """Read SECRET_KEY from environment or generate a transient per-process key."""
    env_key = os.environ.get("SECRET_KEY", "").strip()
    if env_key:
        return env_key
    # Avoid hardcoded secret keys; ephemeral key is fine for stateless demo launches.
    return secrets.token_hex(32)


class BaseConfig:
    """Shared base configuration."""

    APP_NAME = "ReliefIQ AI"
    APP_TAGLINE = "Predict Shortages. Prioritize Relief. Accelerate Recovery."
    TRACK_LABEL = "Hackday 2.0 · Disaster Management Track · DIS05"
    SIMULATED_NOTICE = (
        "Simulated Data Mode: All districts, historical training records, "
        "inventory stocks, ML demand estimates, and allocation recommendations "
        "are synthetic hackathon demonstration data."
    )

    SECRET_KEY = _resolve_secret_key()
    SQLALCHEMY_DATABASE_URI = _normalize_database_url(os.environ.get("DATABASE_URL"))
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {
        "pool_pre_ping": True,
    }

    DATASET_PATH = DATA_DIR / "historical_disaster_demand.csv"
    MODEL_PATH = TRAINED_MODELS_DIR / "demand_rf_model.joblib"
    MODEL_METADATA_PATH = TRAINED_MODELS_DIR / "model_metadata.json"

    AUTO_SEED_DEMO = os.environ.get("AUTO_SEED_DEMO", "true").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    RESOURCE_CATEGORIES = [
        "Food",
        "Drinking Water",
        "Medicine",
        "Emergency Kits",
    ]
    RESOURCE_UNITS = {
        "Food": "meal packs",
        "Drinking Water": "liters",
        "Medicine": "medical kits",
        "Emergency Kits": "kits",
    }
    DISASTER_TYPES = [
        "Flood",
        "Cyclone",
        "Earthquake",
        "Landslide",
        "Drought",
        "Heatwave",
    ]
    SEVERITY_LABELS = {
        1: "Minor",
        2: "Moderate",
        3: "Severe",
        4: "Major",
        5: "Catastrophic",
    }

    JSON_SORT_KEYS = False


class DevelopmentConfig(BaseConfig):
    DEBUG = True


class ProductionConfig(BaseConfig):
    DEBUG = False
    TESTING = False


class TestingConfig(BaseConfig):
    TESTING = True
    DEBUG = False
    AUTO_SEED_DEMO = True
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "testing": TestingConfig,
}


def get_config(config_name: str | None = None) -> type[BaseConfig]:
    name = (config_name or os.environ.get("FLASK_ENV") or "development").lower()
    return CONFIG_MAP.get(name, DevelopmentConfig)
