# Demo Guide — How to Run the Churn Prediction System

This guide walks you through running each piece of the system live. You can
run them in any order, but the recommended demo flow is:
**API → Dashboard → MLflow UI → Drift Detection**.

All commands are run from the repository root (`DEPI_Project/`). The Python
modules resolve their data, model, and metric paths relative to the project
root, so you do not need to change directories into a package folder.

---

## Prerequisites (one-time)

```bash
python 3.12+
pip install -r requirements.txt
```

Open **4 separate terminals** and run one command in each, as described below.

---

## Demo 1 — Run the Scoring API (FastAPI)

**Terminal 1:**

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

**What you'll see:**
```
INFO:     Started server process [xxxx]
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete.
```

**Now open in your browser:**
- http://localhost:8000/docs — interactive Swagger UI
- http://localhost:8000/health — health check
- http://localhost:8000/metadata — model info

**Try a prediction in the Swagger UI:**
1. Click `POST /predict` → "Try it out"
2. Paste this JSON body (a high-risk customer):

```json
{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
  "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
  "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
  "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 180.0
}
```

3. Click "Execute" — you'll get back:

```json
{
  "churn_probability": 0.9082,
  "churn_label": 1,
  "risk_tier": "CRITICAL",
  "top_drivers": [
    {"feature": "Contract_Month-to-month", "direction": "increases churn", ...},
    {"feature": "PaymentMethod_Electronic check", "direction": "increases churn", ...},
    {"feature": "InternetService_Fiber optic", "direction": "increases churn", ...}
  ],
  "latency_ms": 11.5
}
```

**Or use curl from another terminal:**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender":"Female","SeniorCitizen":0,"Partner":"No","Dependents":"No",
    "tenure":2,"PhoneService":"Yes","MultipleLines":"No",
    "InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No",
    "DeviceProtection":"No","TechSupport":"No","StreamingTV":"No",
    "StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes",
    "PaymentMethod":"Electronic check","MonthlyCharges":95.5,"TotalCharges":180.0
  }'
```

**To stop:** press `Ctrl+C` in Terminal 1.

---

## Demo 2 — Run the Streamlit Dashboard

**Terminal 2** (keep Terminal 1 running if you want live API integration):

```bash
streamlit run src/dashboard/app.py --server.port 8501
```

**What you'll see:**
```
You can now view your Streamlit app in your browser.
Local URL: http://localhost:8501
```

**Open in browser:** http://localhost:8501

**5 pages to explore** (use the left sidebar to navigate):

1. **📊 KPI Overview** — total customers, churn rate, at-risk counts, revenue
   at risk, probability distribution, risk tier breakdown
2. **🔍 Segment Drill-down** — pick a segment (Contract, tenure_group,
   InternetService, etc.) and see churn rate per segment + cross-tab heatmap
3. **🎯 Feature Importance** — top 20 features by XGBoost gain + top 10 by
   SHAP value (red = increases churn, green = decreases)
4. **⚠️ Drift Monitoring** — PSI per feature, retrain trigger status, top
   drifted features chart
5. **👤 Customer Scorer** — interactive form: input any customer's raw Telco
   features → get real-time churn prediction with risk tier, top drivers,
   and recommended retention action

**Recommended demo flow on the Customer Scorer page:**
- Set tenure=2, Contract=Month-to-month, InternetService=Fiber optic,
  PaymentMethod=Electronic check, MonthlyCharges=$95 → see CRITICAL risk
- Then change to tenure=65, Contract=Two year, InternetService=DSL,
  PaymentMethod=Credit card (automatic) → see LOW risk

**To stop:** press `Ctrl+C` in Terminal 2.

---

## Demo 3 — Run the MLflow UI (Experiment Tracking)

**Terminal 3:**

```bash
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5000
```

**Open in browser:** http://localhost:5000

**What you'll see:**
- Experiment `churn_prediction_v1` with 5 runs (4 models + 1 production config)
- Click any run to see: parameters, metrics (ROC-AUC, PR-AUC, F1, etc.),
  feature importance artifacts, and the saved model
- Click **Models** (top nav) → `churn_xgboost_prod` → see version 1 with
  `production` alias

**To stop:** press `Ctrl+C` in Terminal 3.

---

## Demo 4 — Run Drift Detection (one-shot script)

**Terminal 4** (no server needed):

```bash
python -m src.monitoring.drift_monitor
```

**What you'll see:**
```
Top 10 drifted features (by PSI):
         tenure 22.822092  major  retrain=True
   TotalCharges  3.804368   major  retrain=True
 MonthlyCharges  1.159412   major  retrain=True
 ...

Drift summary: 3 major, 0 minor, 3 retrain triggers
Retrain recommended: True
```

This simulates a realistic 3-month production drift scenario (customers
getting shorter tenures, higher monthly charges) and shows the system
correctly firing the retrain trigger.

---

## Demo 5 — Trigger Automated Retraining

**Terminal 4** (after Demo 4):

```bash
python -m src.pipeline.retrain --drift-report metrics/m4_drift_report.json
```

**What you'll see:**
```
Retrain decision: True
Reason: 3 major + 0 minor drift features detected

Loading data for retraining...
Retraining xgboost...

Retraining complete:
  Run ID:        xxxx
  Val ROC-AUC:   0.91xx
  Val PR-AUC:    0.74xx
  CV ROC-AUC:    0.95xx
  Train time:    4.0s
  Backed up old model to best_model_backup_xxxxx.pkl
  Saved new model to models/best_model.pkl
```

A new model is logged to MLflow and replaces the production model. The old
model is backed up for rollback.

---

## Demo 6 — View the Reports & Presentation

No commands needed — just open these files:

| Deliverable | Path |
|-------------|------|
| M1 EDA Report (Word) | `reports/M1_EDA_Report.docx` |
| M2 Evaluation Report (Word) | `reports/M2_Evaluation_Report.docx` |
| M5 Final Report (Word) | `reports/M5_Final_Report.docx` |
| M5 Final Presentation (PowerPoint) | `reports/M5_Final_Presentation.pptx` |
| All chart PNGs | `figures/m1/`, `figures/m2/`, `figures/m4/` |
| M1 Jupyter notebook | `notebooks/01_data_pipeline.ipynb` |

---

## Quick Reference — All Commands in One Place

```bash
# 1. Start the API (Terminal 1)
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 2. Start the dashboard (Terminal 2)
streamlit run src/dashboard/app.py --server.port 8501

# 3. Start MLflow UI (Terminal 3)
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5000

# 4. Run drift detection (one-shot)
python -m src.monitoring.drift_monitor

# 5. Trigger retraining (one-shot)
python -m src.pipeline.retrain --drift-report metrics/m4_drift_report.json

# 6. Call the API from Python (one-shot, run after the API is up)
python -c "from src.api.client import ChurnClient; print(ChurnClient('http://localhost:8000').health())"
```

---

## URLs Cheat Sheet

| Service | URL |
|---------|-----|
| FastAPI Swagger docs | http://localhost:8000/docs |
| FastAPI health | http://localhost:8000/health |
| Streamlit dashboard | http://localhost:8501 |
| MLflow UI | http://localhost:5000 |

---

## Troubleshooting

**"Address already in use"** — another process is using the port. Either stop
it or use a different port (`--port 8001`).

**Streamlit shows an error** — run the command from the repository root
(`DEPI_Project/`); the dashboard resolves the `data/`, `models/`, and
`metrics/` folders relative to the project root.

**API returns 400 "Prediction failed"** — check that all 19 customer fields are
present in your request body. The Swagger UI shows the exact required schema.

**Want to reset the model after retraining?** — the original production model is
backed up at `models/best_model_backup_*.pkl`. To restore:
```bash
cp models/best_model_backup_<timestamp>.pkl models/best_model.pkl
```
