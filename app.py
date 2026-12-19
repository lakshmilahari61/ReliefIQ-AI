"""ReliefIQ AI — Flask Application Entry Point & REST API Routes.

AI-Based Disaster Recovery Resource Gap Prediction System
Hackday 2.0 · Disaster Management Track · DIS05
"""
from __future__ import annotations

import os
import platform
from datetime import datetime, timezone
from typing import Any

import sklearn
try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in minimal local envs
    def load_dotenv(*_args, **_kwargs):
        return False
from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    send_file,
    Response,
)
from sqlalchemy import func, or_

from config import BaseConfig, get_config
from models.database_models import (
    AppSetting,
    District,
    PredictionHistory,
    ResourceAllocation,
    ResourceInventory,
    db,
)
from models.ml_model import ensure_model_trained, get_model_metadata, train_and_save_model
from services.allocation_service import generate_allocation_recommendations
from services.prediction_service import (
    build_district_summaries,
    get_all_gap_records,
    get_dashboard_payload,
    run_and_save_prediction,
)
from services.report_service import generate_csv_report, generate_pdf_report
from services.seed_service import seed_demo_data

# Load local .env variables if present (never commits secrets to git)
load_dotenv()


def create_app(config_name: str | None = None) -> Flask:
    """Application factory supporting development, production (Gunicorn), and testing."""
    app = Flask(__name__)
    cfg = get_config(config_name)
    app.config.from_object(cfg)

    db.init_app(app)

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "app_name": app.config["APP_NAME"],
            "app_tagline": app.config["APP_TAGLINE"],
            "track_label": app.config["TRACK_LABEL"],
            "simulated_notice": app.config["SIMULATED_NOTICE"],
            "current_date_display": datetime.now().strftime("%a, %d %b %Y"),
            "resource_categories": app.config["RESOURCE_CATEGORIES"],
            "resource_units": app.config["RESOURCE_UNITS"],
            "disaster_types": app.config["DISASTER_TYPES"],
            "severity_labels": app.config["SEVERITY_LABELS"],
        }

    # Initialize database, ensure trained model artifact exists, and seed demo data
    with app.app_context():
        db.create_all()
        if not app.config.get("TESTING"):
            ensure_model_trained()
        if app.config.get("AUTO_SEED_DEMO", True):
            seed_demo_data(force_reset=False)

    # ------------------------------------------------------------------
    # Page Routes (Server-rendered shell hydrated with live backend data)
    # ------------------------------------------------------------------

    @app.route("/")
    def dashboard_page():
        return render_template("dashboard.html", active_page="dashboard")

    @app.route("/prediction")
    def prediction_page():
        districts = District.query.order_by(District.name.asc()).all()
        model_meta = get_model_metadata()
        recent_predictions = (
            PredictionHistory.query.order_by(PredictionHistory.created_at.desc()).limit(15).all()
        )
        return render_template(
            "prediction.html",
            active_page="prediction",
            districts=[d.to_dict() for d in districts],
            model_meta=model_meta,
            recent_predictions=[p.to_dict() for p in recent_predictions],
        )

    @app.route("/inventory")
    def inventory_page():
        districts = District.query.order_by(District.name.asc()).all()
        return render_template(
            "inventory.html",
            active_page="inventory",
            districts=[d.to_dict() for d in districts],
        )

    @app.route("/district-analysis")
    def district_analysis_page():
        districts = District.query.order_by(District.name.asc()).all()
        return render_template(
            "district_analysis.html",
            active_page="district_analysis",
            districts=[d.to_dict() for d in districts],
        )

    @app.route("/allocation")
    def allocation_page():
        return render_template("allocation.html", active_page="allocation")

    @app.route("/reports")
    def reports_page():
        dashboard = get_dashboard_payload()
        model_meta = get_model_metadata()
        alloc = generate_allocation_recommendations(persist=False)
        return render_template(
            "reports.html",
            active_page="reports",
            kpis=dashboard["kpis"],
            model_meta=model_meta,
            alloc_totals=alloc["totals"],
            generated_at=datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC"),
        )

    @app.route("/settings")
    def settings_page():
        model_meta = get_model_metadata()
        settings_rows = AppSetting.query.order_by(AppSetting.key.asc()).all()
        settings_map = {s.key: s.value for s in settings_rows}
        db_uri = app.config["SQLALCHEMY_DATABASE_URI"]
        db_engine = "SQLite (Local / Ephemeral on free PaaS)" if db_uri.startswith("sqlite") else "PostgreSQL (Persistent)"
        return render_template(
            "settings.html",
            active_page="settings",
            model_meta=model_meta,
            settings=settings_map,
            system_info={
                "python_version": platform.python_version(),
                "sklearn_version": sklearn.__version__,
                "db_engine": db_engine,
                "environment": os.environ.get("FLASK_ENV", "development"),
                "districts_count": District.query.count(),
                "inventory_count": ResourceInventory.query.count(),
                "predictions_count": PredictionHistory.query.count(),
                "allocations_count": ResourceAllocation.query.count(),
            },
        )

    # ------------------------------------------------------------------
    # REST API Routes
    # ------------------------------------------------------------------

    @app.route("/api/health")
    def api_health():
        return jsonify(
            {
                "status": "healthy",
                "service": app.config["APP_NAME"],
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

    @app.route("/api/dashboard")
    def api_dashboard():
        return jsonify(get_dashboard_payload())

    @app.route("/api/districts")
    def api_districts():
        districts = District.query.order_by(District.name.asc()).all()
        return jsonify({"districts": [d.to_dict() for d in districts]})

    @app.route("/api/model-info")
    def api_model_info():
        return jsonify(get_model_metadata())

    @app.route("/api/model/retrain", methods=["POST"])
    def api_model_retrain():
        body = request.get_json(silent=True) or {}
        regenerate = bool(body.get("regenerate_dataset", False))
        meta = train_and_save_model(force_regenerate_data=regenerate)
        return jsonify(
            {
                "message": "Random Forest model retrained and saved successfully.",
                "model_meta": meta,
            }
        )

    # --- Prediction API ---

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        payload = request.get_json(silent=True)
        if not payload:
            return jsonify({"error": "Invalid JSON request body."}), 400
        try:
            result = run_and_save_prediction(payload, source="manual")
            return jsonify(result), 201
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            db.session.rollback()
            app.logger.exception("Prediction request failed")
            return jsonify({"error": "Failed to generate prediction due to an internal error."}), 500

    @app.route("/api/predictions/history")
    def api_prediction_history():
        limit = request.args.get("limit", default=25, type=int)
        limit = max(1, min(200, limit))
        rows = (
            PredictionHistory.query.order_by(PredictionHistory.created_at.desc())
            .limit(limit)
            .all()
        )
        return jsonify({"predictions": [r.to_dict() for r in rows]})

    @app.route("/api/predictions/<int:prediction_id>", methods=["DELETE"])
    def api_delete_prediction(prediction_id: int):
        row = db.session.get(PredictionHistory, prediction_id)
        if not row:
            return jsonify({"error": "Prediction record not found."}), 404
        db.session.delete(row)
        db.session.commit()
        return jsonify({"message": "Prediction record deleted."})

    # --- Inventory CRUD API ---

    @app.route("/api/inventory", methods=["GET"])
    def api_list_inventory():
        district_id = request.args.get("district_id", type=int)
        category = request.args.get("category", default="", type=str).strip()
        search = request.args.get("search", default="", type=str).strip()

        query = ResourceInventory.query.join(District, ResourceInventory.district_id == District.id)
        if district_id:
            query = query.filter(ResourceInventory.district_id == district_id)
        if category:
            query = query.filter(ResourceInventory.resource_category == category)
        if search:
            like = f"%{search}%"
            query = query.filter(
                or_(
                    District.name.ilike(like),
                    ResourceInventory.resource_category.ilike(like),
                    ResourceInventory.warehouse_name.ilike(like),
                    ResourceInventory.notes.ilike(like),
                )
            )

        items = query.order_by(District.name.asc(), ResourceInventory.resource_category.asc()).all()

        # Compute totals per category for clean summary bar
        totals_by_cat: dict[str, float] = {}
        for item in items:
            totals_by_cat[item.resource_category] = (
                totals_by_cat.get(item.resource_category, 0.0) + float(item.available_quantity)
            )

        return jsonify(
            {
                "items": [item.to_dict() for item in items],
                "count": len(items),
                "totals_by_category": totals_by_cat,
            }
        )

    @app.route("/api/inventory", methods=["POST"])
    def api_create_inventory():
        data = request.get_json(silent=True) or {}
        try:
            district_id = int(data.get("district_id", 0))
            quantity = float(data.get("available_quantity", -1))
        except (TypeError, ValueError):
            return jsonify({"error": "District and quantity must be valid numeric values."}), 400

        district = db.session.get(District, district_id)
        if not district:
            return jsonify({"error": "Selected district does not exist."}), 400

        category = str(data.get("resource_category", "")).strip()
        if category not in BaseConfig.RESOURCE_CATEGORIES:
            return jsonify({"error": "Invalid resource category."}), 400

        if quantity < 0:
            return jsonify({"error": "Available quantity cannot be negative."}), 400

        unit = str(data.get("unit", "")).strip() or BaseConfig.RESOURCE_UNITS[category]
        warehouse = str(data.get("warehouse_name", "")).strip() or f"{district.code} Relief Depot"
        notes = str(data.get("notes", "")).strip()[:255]

        entry = ResourceInventory(
            district_id=district.id,
            resource_category=category,
            available_quantity=round(quantity, 2),
            unit=unit[:40],
            warehouse_name=warehouse[:120],
            notes=notes,
        )
        db.session.add(entry)
        db.session.commit()
        return jsonify({"message": "Inventory record added successfully.", "item": entry.to_dict()}), 201

    @app.route("/api/inventory/<int:item_id>", methods=["PUT", "PATCH"])
    def api_update_inventory(item_id: int):
        entry = db.session.get(ResourceInventory, item_id)
        if not entry:
            return jsonify({"error": "Inventory record not found."}), 404

        data = request.get_json(silent=True) or {}

        if "district_id" in data:
            try:
                district_id = int(data["district_id"])
            except (TypeError, ValueError):
                return jsonify({"error": "Invalid district ID."}), 400
            if not db.session.get(District, district_id):
                return jsonify({"error": "Selected district does not exist."}), 400
            entry.district_id = district_id

        if "resource_category" in data:
            category = str(data["resource_category"]).strip()
            if category not in BaseConfig.RESOURCE_CATEGORIES:
                return jsonify({"error": "Invalid resource category."}), 400
            entry.resource_category = category

        if "available_quantity" in data:
            try:
                qty = float(data["available_quantity"])
            except (TypeError, ValueError):
                return jsonify({"error": "Quantity must be a valid number."}), 400
            if qty < 0:
                return jsonify({"error": "Available quantity cannot be negative."}), 400
            entry.available_quantity = round(qty, 2)

        if "unit" in data and str(data["unit"]).strip():
            entry.unit = str(data["unit"]).strip()[:40]
        if "warehouse_name" in data and str(data["warehouse_name"]).strip():
            entry.warehouse_name = str(data["warehouse_name"]).strip()[:120]
        if "notes" in data:
            entry.notes = str(data["notes"]).strip()[:255]

        db.session.commit()
        return jsonify({"message": "Inventory record updated successfully.", "item": entry.to_dict()})

    @app.route("/api/inventory/<int:item_id>", methods=["DELETE"])
    def api_delete_inventory(item_id: int):
        entry = db.session.get(ResourceInventory, item_id)
        if not entry:
            return jsonify({"error": "Inventory record not found."}), 404
        db.session.delete(entry)
        db.session.commit()
        return jsonify({"message": "Inventory record deleted successfully."})

    # --- District Analysis API ---

    @app.route("/api/district-analysis")
    def api_district_analysis():
        district_filter = request.args.get("district", default="", type=str).strip() or None
        category_filter = request.args.get("category", default="", type=str).strip() or None
        priority_filter = request.args.get("priority", default="", type=str).strip() or None

        records = get_all_gap_records(
            district_filter=district_filter,
            category_filter=category_filter,
            priority_filter=priority_filter,
        )
        summaries = build_district_summaries(records)

        return jsonify(
            {
                "summaries": summaries,
                "records": records,
                "count": len(records),
                "simulated_notice": BaseConfig.SIMULATED_NOTICE,
            }
        )

    # --- Allocation Recommendation API ---

    @app.route("/api/allocations")
    def api_allocations():
        category_filter = request.args.get("category", default="", type=str).strip() or None
        plan = generate_allocation_recommendations(category_filter=category_filter, persist=False)
        saved_history = (
            ResourceAllocation.query.order_by(ResourceAllocation.created_at.desc()).limit(25).all()
        )
        plan["saved_history"] = [s.to_dict() for s in saved_history]
        return jsonify(plan)

    @app.route("/api/allocations/approve", methods=["POST"])
    def api_approve_allocations():
        data = request.get_json(silent=True) or {}
        category_filter = str(data.get("category", "")).strip() or None
        plan = generate_allocation_recommendations(category_filter=category_filter, persist=True)
        return jsonify(
            {
                "message": f"Saved {plan['totals']['saved_count']} allocation recommendations to the database.",
                **plan,
            }
        )

    # --- Reports Export API ---

    @app.route("/api/reports/pdf")
    def api_report_pdf():
        pdf_buffer = generate_pdf_report()
        filename = f"ReliefIQ_AI_Recovery_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
        return send_file(
            pdf_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=filename,
        )

    @app.route("/api/reports/csv")
    def api_report_csv():
        csv_buffer = generate_csv_report()
        filename = f"ReliefIQ_AI_Gap_Analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
        return Response(
            csv_buffer.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    # --- Settings & Demo Reset API ---

    @app.route("/api/settings", methods=["GET", "POST"])
    def api_settings():
        if request.method == "GET":
            rows = AppSetting.query.order_by(AppSetting.key.asc()).all()
            return jsonify({"settings": {r.key: r.value for r in rows}})

        data = request.get_json(silent=True) or {}
        allowed_keys = {
            "organization_name",
            "default_region",
            "critical_threshold_pct",
            "high_threshold_pct",
            "medium_threshold_pct",
        }
        updated = []
        for key, value in data.items():
            if key not in allowed_keys:
                continue
            row = db.session.get(AppSetting, key)
            if row:
                row.value = str(value).strip()[:255]
            else:
                db.session.add(AppSetting(key=key, value=str(value).strip()[:255]))
            updated.append(key)
        db.session.commit()
        return jsonify({"message": "Settings updated successfully.", "updated": updated})

    @app.route("/api/demo/reset", methods=["POST"])
    def api_demo_reset():
        counts = seed_demo_data(force_reset=True)
        return jsonify(
            {
                "message": "Synthetic demonstration data reset successfully.",
                "counts": counts,
            }
        )

    # ------------------------------------------------------------------
    # Error Handlers
    # ------------------------------------------------------------------

    @app.errorhandler(404)
    def handle_404(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "API endpoint not found."}), 404
        return render_template("dashboard.html", active_page="dashboard"), 404

    @app.errorhandler(500)
    def handle_500(err):
        db.session.rollback()
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error."}), 500
        return jsonify({"error": "Internal server error."}), 500

    return app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_ENV") != "production")
