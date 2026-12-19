"""SQLAlchemy database models for ReliefIQ AI."""
from __future__ import annotations

from datetime import datetime, timezone

from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import CheckConstraint

db = SQLAlchemy()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class District(db.Model):
    """Affected fictional demonstration district and its active disaster scenario."""

    __tablename__ = "districts"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), unique=True, nullable=False, index=True)
    code = db.Column(db.String(20), unique=True, nullable=False)
    region = db.Column(db.String(100), nullable=False, default="Central Zone")
    disaster_type = db.Column(db.String(50), nullable=False)
    disaster_severity = db.Column(db.Integer, nullable=False, default=3)
    affected_population = db.Column(db.Integer, nullable=False, default=5000)
    population_density = db.Column(db.Float, nullable=False, default=500.0)
    days_since_disaster = db.Column(db.Integer, nullable=False, default=3)
    rainfall_mm = db.Column(db.Float, nullable=False, default=0.0)
    temperature_c = db.Column(db.Float, nullable=False, default=28.0)
    road_accessibility = db.Column(db.Float, nullable=False, default=0.75)
    is_simulated = db.Column(db.Boolean, nullable=False, default=True)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    __table_args__ = (
        CheckConstraint("disaster_severity >= 1 AND disaster_severity <= 5", name="ck_district_severity"),
        CheckConstraint("affected_population >= 0", name="ck_district_pop"),
        CheckConstraint("road_accessibility >= 0 AND road_accessibility <= 1", name="ck_district_access"),
    )

    inventories = db.relationship(
        "ResourceInventory",
        back_populates="district",
        cascade="all, delete-orphan",
        lazy=True,
    )
    predictions = db.relationship(
        "PredictionHistory",
        back_populates="district",
        lazy=True,
    )
    allocations = db.relationship(
        "ResourceAllocation",
        back_populates="district",
        cascade="all, delete-orphan",
        lazy=True,
    )

    def to_feature_dict(self, resource_category: str, days_override: int | None = None) -> dict:
        return {
            "district": self.name,
            "disaster_type": self.disaster_type,
            "disaster_severity": self.disaster_severity,
            "affected_population": self.affected_population,
            "population_density": self.population_density,
            "days_since_disaster": days_override if days_override is not None else self.days_since_disaster,
            "rainfall_mm": self.rainfall_mm,
            "temperature_c": self.temperature_c,
            "road_accessibility": self.road_accessibility,
            "resource_category": resource_category,
        }

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "code": self.code,
            "region": self.region,
            "disaster_type": self.disaster_type,
            "disaster_severity": self.disaster_severity,
            "affected_population": self.affected_population,
            "population_density": round(self.population_density, 1),
            "days_since_disaster": self.days_since_disaster,
            "rainfall_mm": round(self.rainfall_mm, 1),
            "temperature_c": round(self.temperature_c, 1),
            "road_accessibility": round(self.road_accessibility, 2),
            "is_simulated": self.is_simulated,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class ResourceInventory(db.Model):
    """Available essential resource inventory stock per district and warehouse."""

    __tablename__ = "resource_inventory"

    id = db.Column(db.Integer, primary_key=True)
    district_id = db.Column(db.Integer, db.ForeignKey("districts.id", ondelete="CASCADE"), nullable=False, index=True)
    resource_category = db.Column(db.String(60), nullable=False, index=True)
    available_quantity = db.Column(db.Float, nullable=False, default=0.0)
    unit = db.Column(db.String(40), nullable=False)
    warehouse_name = db.Column(db.String(120), nullable=False, default="Central Relief Depot")
    notes = db.Column(db.String(255), nullable=True)
    last_updated = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    __table_args__ = (
        CheckConstraint("available_quantity >= 0", name="ck_inventory_non_negative"),
    )

    district = db.relationship("District", back_populates="inventories")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "district_id": self.district_id,
            "district_name": self.district.name if self.district else "Unknown",
            "district_code": self.district.code if self.district else "",
            "resource_category": self.resource_category,
            "available_quantity": round(self.available_quantity, 0),
            "unit": self.unit,
            "warehouse_name": self.warehouse_name,
            "notes": self.notes or "",
            "last_updated": self.last_updated.isoformat() if self.last_updated else None,
        }


class PredictionHistory(db.Model):
    """Persisted record of ML demand predictions and associated gap assessments."""

    __tablename__ = "prediction_history"

    id = db.Column(db.Integer, primary_key=True)
    district_id = db.Column(db.Integer, db.ForeignKey("districts.id", ondelete="SET NULL"), nullable=True)
    district_name = db.Column(db.String(100), nullable=False, index=True)
    disaster_type = db.Column(db.String(50), nullable=False)
    disaster_severity = db.Column(db.Integer, nullable=False)
    affected_population = db.Column(db.Integer, nullable=False)
    population_density = db.Column(db.Float, nullable=False)
    days_since_disaster = db.Column(db.Integer, nullable=False)
    rainfall_mm = db.Column(db.Float, nullable=False, default=0.0)
    temperature_c = db.Column(db.Float, nullable=False, default=28.0)
    road_accessibility = db.Column(db.Float, nullable=False, default=0.75)
    resource_category = db.Column(db.String(60), nullable=False, index=True)
    predicted_demand = db.Column(db.Float, nullable=False)
    available_inventory = db.Column(db.Float, nullable=False, default=0.0)
    resource_gap = db.Column(db.Float, nullable=False, default=0.0)
    shortage_percentage = db.Column(db.Float, nullable=False, default=0.0)
    status = db.Column(db.String(20), nullable=False, default="BALANCED")
    priority = db.Column(db.String(20), nullable=False, default="Sufficient")
    unit = db.Column(db.String(40), nullable=False)
    source = db.Column(db.String(30), nullable=False, default="manual")
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now, index=True)

    district = db.relationship("District", back_populates="predictions")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "district_id": self.district_id,
            "district_name": self.district_name,
            "disaster_type": self.disaster_type,
            "disaster_severity": self.disaster_severity,
            "affected_population": self.affected_population,
            "population_density": round(self.population_density, 1),
            "days_since_disaster": self.days_since_disaster,
            "rainfall_mm": round(self.rainfall_mm, 1),
            "temperature_c": round(self.temperature_c, 1),
            "road_accessibility": round(self.road_accessibility, 2),
            "resource_category": self.resource_category,
            "predicted_demand": round(self.predicted_demand, 0),
            "available_inventory": round(self.available_inventory, 0),
            "resource_gap": round(self.resource_gap, 0),
            "shortage_percentage": round(self.shortage_percentage, 1),
            "status": self.status,
            "priority": self.priority,
            "unit": self.unit,
            "source": self.source,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ResourceAllocation(db.Model):
    """Saved resource allocation recommendations for auditability and tracking."""

    __tablename__ = "resource_allocations"

    id = db.Column(db.Integer, primary_key=True)
    district_id = db.Column(db.Integer, db.ForeignKey("districts.id", ondelete="CASCADE"), nullable=False, index=True)
    resource_category = db.Column(db.String(60), nullable=False, index=True)
    unit = db.Column(db.String(40), nullable=False)
    required_quantity = db.Column(db.Float, nullable=False)
    available_quantity = db.Column(db.Float, nullable=False)
    suggested_allocation = db.Column(db.Float, nullable=False)
    remaining_shortage = db.Column(db.Float, nullable=False)
    priority = db.Column(db.String(20), nullable=False)
    source_summary = db.Column(db.String(255), nullable=False)
    explanation = db.Column(db.Text, nullable=False)
    status = db.Column(db.String(30), nullable=False, default="Recommended")
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now, index=True)

    __table_args__ = (
        CheckConstraint("suggested_allocation >= 0", name="ck_alloc_non_negative"),
        CheckConstraint("suggested_allocation <= available_quantity + 0.01", name="ck_alloc_within_stock"),
    )

    district = db.relationship("District", back_populates="allocations")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "district_id": self.district_id,
            "district_name": self.district.name if self.district else "Unknown",
            "resource_category": self.resource_category,
            "unit": self.unit,
            "required_quantity": round(self.required_quantity, 0),
            "available_quantity": round(self.available_quantity, 0),
            "suggested_allocation": round(self.suggested_allocation, 0),
            "remaining_shortage": round(self.remaining_shortage, 0),
            "priority": self.priority,
            "source_summary": self.source_summary,
            "explanation": self.explanation,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class AppSetting(db.Model):
    """Simple key-value configuration stored in the database."""

    __tablename__ = "app_settings"

    key = db.Column(db.String(80), primary_key=True)
    value = db.Column(db.String(255), nullable=False)
    description = db.Column(db.String(255), nullable=True)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "value": self.value,
            "description": self.description or "",
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
