# ReliefIQ AI — AI-Based Disaster Recovery Resource Gap Prediction System

**Hackday 2.0 · Disaster Management Track · Problem Statement DIS05**

> *Predict Shortages. Prioritize Relief. Accelerate Recovery.*

ReliefIQ AI is a full-stack disaster recovery decision-support command center built with **Flask**, **Scikit-learn (Random Forest Regression)**, **SQLAlchemy**, **Bootstrap 5**, **Chart.js**, and **ReportLab**. It forecasts essential supply demand across affected districts, compares ML predictions against live inventory, flags critical shortages, recommends stock-constrained resource allocations, and exports executive PDF/CSV reports.

> **Simulated Data Disclaimer:** All districts, historical training records, inventory quantities, ML demand predictions, and allocation recommendations in this project are **synthetic demonstration data** created for hackathon evaluation. Do not use them for real emergency operations or life-safety decisions.

---

## Key Features

1. **Executive Overview Dashboard (`/`)**
   - 6 backend-driven KPI cards: Affected Districts, Resources Tracked, Predicted Demand, Total Shortage, Critical Alerts, Urgent Districts.
   - 5 interactive Chart.js visualizations:
     - Resource Demand vs. Available Inventory (with Coverage % / Raw Units toggle).
     - Resource Distribution by Category.
     - District-wise Shortage Comparison.
     - Predicted Demand Trend (multi-day ML inference from Day 1 to Day 14).
     - Resource Availability Status breakdown.
   - Priority shortage alerts table sorted by urgency.

2. **Genuine Machine Learning Prediction Engine (`/prediction`)**
   - Reproducible **1,600-record synthetic historical dataset** (`data/historical_disaster_demand.csv`) generated via `data/generate_dataset.py`.
   - End-to-end Scikit-learn pipeline (`ColumnTransformer` + `TransformedTargetRegressor` + `RandomForestRegressor`):
     - Numerical: `SimpleImputer(strategy="median")` + `StandardScaler()`
     - Categorical: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
     - Model: `RandomForestRegressor(n_estimators=250, max_depth=24, max_features=0.8)` with `log1p / expm1` target transform for balanced accuracy across both high-volume (`Drinking Water`) and lower-volume (`Medicine`) categories.
   - **Zero Data Leakage:** Inventory stock quantities are strictly excluded from model input features.
   - Saved with `joblib` to `trained_models/demand_rf_model.joblib` alongside `trained_models/model_metadata.json` — loads instantaneously without retraining on startup.
   - Displays honest held-out test metrics (**MAE, RMSE, R², 5-fold CV R²**), per-category evaluation table, feature importance chart, and persistent prediction history.

3. **Resource Gap Analysis Engine**
   - `Resource Gap = Predicted Demand − Available Inventory`
   - Status: `SHORTAGE` (> 0), `SURPLUS` (< 0), `BALANCED` (0)
   - `Shortage % = (Shortage / Predicted Demand) × 100` (safe zero-demand handling)
   - Priority tiers: **Critical** (≥ 50%), **High** (≥ 30%), **Medium** (≥ 10%), **Low** (> 0% & < 10%), **Sufficient** (no shortage).

4. **Inventory Management (`/inventory`)**
   - Full CRUD backed by SQLite/SQLAlchemy: add, edit, delete entries, search, filter by district & category.
   - Strict frontend and backend validation rejecting negative stock quantities.

5. **District Analysis (`/district-analysis`)**
   - 10 fictional demonstration districts spanning Flood, Cyclone, Earthquake, Landslide, Drought, and Heatwave scenarios.
   - Filterable by district, resource category, and priority tier.
   - Demonstrates Critical, High, Medium, Low, Sufficient, and Surplus states immediately upon first launch.

6. **Intelligent Resource Allocation (`/allocation`)**
   - Greedy priority-ordered transfer engine strictly constrained by transferable surplus pool (`Suggested Allocation ≤ Available Pool`).
   - Provides per-recommendation donor sources, remaining shortage, and human-readable planning explanations.
   - Supports persisting approved allocation snapshots to the database.

7. **Reports & Exports (`/reports`)**
   - On-demand landscape A4 **PDF report** (`ReportLab`) containing KPIs, ML evaluation metrics, district-wise demand/shortages, and allocation recommendations.
   - Downloadable **CSV** export of current gap analysis.

8. **Settings & Model Operations (`/settings`)**
   - Persistent workspace configuration, runtime/database environment info, one-click model retraining (with optional dataset regeneration), and clean demo data reset.

---

## Verified Model Metrics (Held-Out 20% Test Split)

Computed automatically on `data/historical_disaster_demand.csv` (1,600 synthetic records; 1,280 train / 320 test):

| Metric | Overall |
| --- | ---: |
| **MAE** | 10,074.19 |
| **RMSE** | 25,971.29 |
| **R² Score** | **0.9464** |
| **5-Fold CV R²** | **0.9590 ± 0.0092** |

| Resource Category | Unit | Test Samples | MAE | RMSE | R² Score |
| --- | --- | ---: | ---: | ---: | ---: |
| Food | meal packs | 82 | 8,405.81 | 16,317.51 | 0.9127 |
| Drinking Water | liters | 80 | 29,167.26 | 49,121.89 | 0.9037 |
| Medicine | medical kits | 80 | 907.55 | 1,488.04 | 0.9233 |
| Emergency Kits | kits | 78 | 1,647.17 | 3,192.97 | 0.8363 |

*(Metrics reflect performance on synthetic demonstration data only.)*

---

## Project Structure

```text
ReliefIQ AI/
├── app.py                     # Flask app factory, page & REST API routes
├── config.py                  # Environment-based configuration
├── requirements.txt           # Python dependencies
├── Procfile                   # Gunicorn production entrypoint
├── gunicorn.conf.py           # Gunicorn tuning for Render
├── render.yaml                # Render Blueprint specification
├── .env.example               # Example environment variables
├── .gitignore
├── data/
│   ├── generate_dataset.py    # Synthetic 1,600-record dataset generator
│   └── historical_disaster_demand.csv
├── models/
│   ├── database_models.py     # SQLAlchemy models
│   └── ml_model.py            # Scikit-learn pipeline (train/save/load/predict)
├── services/
│   ├── seed_service.py        # Seeds 10 districts & ML-calibrated opening stock
│   ├── prediction_service.py  # Gap analysis, dashboard payload & trend inference
│   ├── allocation_service.py  # Stock-constrained allocation optimizer
│   └── report_service.py      # ReportLab PDF & CSV exports
├── trained_models/
│   ├── demand_rf_model.joblib # Saved ML pipeline artifact
│   └── model_metadata.json    # Real computed metrics & feature importances
├── instance/
│   └── reliefiq.db            # Local SQLite database (auto-created)
├── templates/                 # Jinja2 templates (dark navy EOC command UI)
├── static/
│   ├── css/style.css
│   └── js/dashboard.js
└── tests/
    └── test_app.py            # Automated pytest suite
```

---

## Running Locally

```bash
# 1. Create and activate virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Copy environment template
cp .env.example .env

# 4. (Optional) Regenerate dataset & retrain model
python -m models.ml_model

# 5. Start the application
python app.py
```

Open `http://127.0.0.1:5000` in your browser. The database (`instance/reliefiq.db`) is automatically initialized and populated with demonstration data on first launch.

### Running Tests

```bash
pytest -v
```

---

## Deploying on Render

1. Push this repository to GitHub.
2. In the **Render Dashboard**, click **New → Blueprint** (uses `render.yaml`) or **New → Web Service**.
3. Configure the Web Service:
   - **Runtime:** Python 3.12
   - **Build Command:**
     ```bash
     pip install -r requirements.txt && python -c "from models.ml_model import ensure_model_trained; ensure_model_trained()"
     ```
   - **Start Command:**
     ```bash
     gunicorn -c gunicorn.conf.py "app:create_app()"
     ```
   - **Health Check Path:** `/api/health`
4. Set environment variables:
   - `FLASK_ENV=production`
   - `SECRET_KEY=<generate a long random string>`
   - `AUTO_SEED_DEMO=true`
5. Click **Deploy Web Service**.

### Important Note on SQLite Persistence on Ephemeral Hosts

Render's free web service tier uses an **ephemeral filesystem**. Local changes written to `instance/reliefiq.db` reset whenever the service redeploys or restarts. For persistent production storage:
- **Recommended:** Provision a **Render PostgreSQL** database, uncomment `psycopg2-binary>=2.9.9` in `requirements.txt`, and set `DATABASE_URL` to your PostgreSQL connection string (`config.py` automatically normalizes `postgres://` to `postgresql://`).
- **Alternative:** Attach a **Render Persistent Disk** mounted at `/opt/render/project/src/instance` (available on paid plans).
