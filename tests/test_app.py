"""Automated test suite for ReliefIQ AI backend, ML pipeline, gap logic, CRUD, allocation, and PDF export."""
from __future__ import annotations

import pytest

from app import create_app
from config import BaseConfig
from models.ml_model import FEATURE_COLUMNS, get_model_metadata, predict_single
from services.prediction_service import compute_gap_analysis


@pytest.fixture()
def app():
    application = create_app("testing")
    yield application


@pytest.fixture()
def client(app):
    return app.test_client()


# ----------------------------------------------------------------------
# 1. All HTML Pages Load Cleanly
# ----------------------------------------------------------------------

@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/prediction",
        "/inventory",
        "/district-analysis",
        "/allocation",
        "/reports",
        "/settings",
    ],
)
def test_all_pages_return_200(client, path):
    resp = client.get(path)
    assert resp.status_code == 200
    assert b"ReliefIQ AI" in resp.data


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"


# ----------------------------------------------------------------------
# 2. Machine Learning Pipeline & No Data Leakage
# ----------------------------------------------------------------------

def test_ml_model_metadata_and_no_leakage():
    meta = get_model_metadata()
    assert meta["dataset_records"] >= 1000
    assert meta["metrics"]["r2"] > 0.80
    assert meta["metrics"]["mae"] > 0
    assert meta["metrics"]["rmse"] > 0
    assert "available_inventory" not in FEATURE_COLUMNS
    assert "inventory" not in " ".join(FEATURE_COLUMNS).lower()
    assert BaseConfig.MODEL_PATH.exists()
    assert BaseConfig.DATASET_PATH.exists()


def test_ml_inference_handles_missing_weather_values():
    pred = predict_single(
        {
            "district": "Coastal Bay",
            "disaster_type": "Cyclone",
            "disaster_severity": 5,
            "affected_population": 30000,
            "population_density": 1480,
            "days_since_disaster": 2,
            "rainfall_mm": None,
            "temperature_c": None,
            "road_accessibility": None,
            "resource_category": "Drinking Water",
        }
    )
    assert pred > 0


# ----------------------------------------------------------------------
# 3. Resource Gap Analysis Math & Priority Rules
# ----------------------------------------------------------------------

def test_gap_analysis_critical_high_medium_low_sufficient_surplus_zero():
    assert compute_gap_analysis(1000, 400)["priority"] == "Critical"
    assert compute_gap_analysis(1000, 400)["status"] == "SHORTAGE"
    assert compute_gap_analysis(1000, 650)["priority"] == "High"
    assert compute_gap_analysis(1000, 850)["priority"] == "Medium"
    assert compute_gap_analysis(1000, 950)["priority"] == "Low"

    balanced = compute_gap_analysis(1000, 1000)
    assert balanced["status"] == "BALANCED"
    assert balanced["priority"] == "Sufficient"
    assert balanced["shortage_percentage"] == 0.0

    surplus = compute_gap_analysis(1000, 1300)
    assert surplus["status"] == "SURPLUS"
    assert surplus["resource_gap"] == -300
    assert surplus["priority"] == "Sufficient"

    zero_demand = compute_gap_analysis(0, 100)
    assert zero_demand["shortage_percentage"] == 0.0
    assert zero_demand["priority"] == "Sufficient"


# ----------------------------------------------------------------------
# 4. Dashboard & Seeded Scenario Coverage
# ----------------------------------------------------------------------

def test_dashboard_api_returns_rich_live_data(client):
    resp = client.get("/api/dashboard")
    assert resp.status_code == 200
    data = resp.get_json()
    kpis = data["kpis"]
    assert kpis["total_districts"] >= 8
    assert kpis["total_resources_tracked"] >= 32
    assert kpis["total_predicted_demand"] > 0
    assert kpis["critical_alerts_count"] >= 1
    assert len(data["charts"]["category_summary"]) == 4
    assert len(data["charts"]["demand_trend"]["days"]) >= 6


# ----------------------------------------------------------------------
# 5. Prediction API Validation & Persistence
# ----------------------------------------------------------------------

def test_prediction_api_creates_and_deletes_history(client):
    resp = client.post(
        "/api/predict",
        json={
            "district": "Riverbend Delta",
            "disaster_type": "Flood",
            "disaster_severity": 4,
            "affected_population": 20000,
            "days_since_disaster": 3,
            "rainfall_mm": 190,
            "temperature_c": 27,
            "road_accessibility": 0.45,
            "resource_category": "Medicine",
        },
    )
    assert resp.status_code == 201
    result = resp.get_json()
    assert result["gap"]["predicted_demand"] > 0
    pred_id = result["prediction"]["id"]

    del_resp = client.delete(f"/api/predictions/{pred_id}")
    assert del_resp.status_code == 200


def test_prediction_api_rejects_invalid_inputs(client):
    bad = client.post(
        "/api/predict",
        json={
            "district": "Coastal Bay",
            "disaster_type": "Flood",
            "disaster_severity": 9,  # invalid
            "affected_population": 5000,
            "days_since_disaster": 2,
            "resource_category": "Food",
        },
    )
    assert bad.status_code == 400


# ----------------------------------------------------------------------
# 6. Inventory CRUD & Negative Quantity Prevention
# ----------------------------------------------------------------------

def test_inventory_crud_lifecycle(client):
    districts = client.get("/api/districts").get_json()["districts"]
    d_id = districts[0]["id"]

    # Reject negative stock
    neg = client.post(
        "/api/inventory",
        json={
            "district_id": d_id,
            "resource_category": "Food",
            "available_quantity": -50,
            "unit": "meal packs",
        },
    )
    assert neg.status_code == 400

    # Create
    created = client.post(
        "/api/inventory",
        json={
            "district_id": d_id,
            "resource_category": "Food",
            "available_quantity": 2500,
            "unit": "meal packs",
            "warehouse_name": "Unit Test Depot",
            "notes": "Temp test stock",
        },
    )
    assert created.status_code == 201
    item_id = created.get_json()["item"]["id"]

    # Search
    listed = client.get("/api/inventory?search=Unit Test Depot").get_json()
    assert listed["count"] == 1

    # Update
    updated = client.put(
        f"/api/inventory/{item_id}",
        json={"available_quantity": 3200, "notes": "Updated stock"},
    )
    assert updated.status_code == 200
    assert updated.get_json()["item"]["available_quantity"] == 3200

    # Reject negative update
    bad_update = client.put(f"/api/inventory/{item_id}", json={"available_quantity": -1})
    assert bad_update.status_code == 400

    # Delete
    deleted = client.delete(f"/api/inventory/{item_id}")
    assert deleted.status_code == 200


# ----------------------------------------------------------------------
# 7. Allocation Constraints (Never Over-Allocates Available Pool)
# ----------------------------------------------------------------------

def test_allocation_respects_stock_constraints_and_saves(client):
    resp = client.get("/api/allocations")
    assert resp.status_code == 200
    plan = resp.get_json()
    assert len(plan["recommendations"]) > 0

    for summary in plan["category_summaries"]:
        assert summary["total_allocated"] <= summary["transferable_surplus_pool"] + 0.01
        assert summary["total_allocated"] >= 0

    for rec in plan["recommendations"]:
        assert rec["suggested_allocation"] <= rec["available_quantity"] + 0.01
        assert rec["suggested_allocation"] <= rec["required_quantity"] + 0.01
        assert rec["remaining_shortage"] >= 0
        assert len(rec["explanation"]) > 15

    save_resp = client.post("/api/allocations/approve", json={})
    assert save_resp.status_code == 200
    assert save_resp.get_json()["totals"]["saved_count"] > 0


# ----------------------------------------------------------------------
# 8. Reports (PDF & CSV Downloads)
# ----------------------------------------------------------------------

def test_pdf_and_csv_report_downloads(client):
    pdf_resp = client.get("/api/reports/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert pdf_resp.data.startswith(b"%PDF")
    assert len(pdf_resp.data) > 2000

    csv_resp = client.get("/api/reports/csv")
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.mimetype
    assert b"District,Code,Region" in csv_resp.data
    assert b"Coastal Bay" in csv_resp.data


# ----------------------------------------------------------------------
# 9. Settings & District Analysis Filters
# ----------------------------------------------------------------------

def test_district_analysis_filters(client):
    resp = client.get("/api/district-analysis?priority=Critical")
    assert resp.status_code == 200
    records = resp.get_json()["records"]
    assert all(r["priority"] == "Critical" for r in records)


def test_settings_update(client):
    resp = client.post("/api/settings", json={"organization_name": "Hackday Test Ops"})
    assert resp.status_code == 200
    fetched = client.get("/api/settings").get_json()["settings"]
    assert fetched["organization_name"] == "Hackday Test Ops"
