"""
Milestone 3 — FastAPI Churn Scoring Service.

Endpoints:
    GET  /health         — service liveness
    GET  /metadata       — model info, feature schema, threshold
    POST /predict        — score one customer (raw Telco features)
    POST /predict/batch  — score many customers
    POST /predict/raw    — score a pre-processed feature vector (already one-hot)

Run:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations
import json, os, time, logging
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np
import pandas as pd
import joblib
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

logger = logging.getLogger("churn_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

# ---------- Paths ----------
# src/api/main.py -> src/api -> src -> project root
ROOT = Path(__file__).resolve().parents[2]
MDL_DIR  = ROOT / "models"
PROC_DIR = ROOT / "data" / "processed"
ART_DIR  = ROOT / "data" / "artifacts"
MET_DIR  = ROOT / "metrics"

# ---------- Load artifacts at startup ----------
MODEL = joblib.load(MDL_DIR / "best_model.pkl")
FEATURE_NAMES = json.load(open(PROC_DIR / "feature_names.json"))
PIPELINE = joblib.load(ART_DIR / "preprocessing_pipeline.joblib")
THRESHOLD_CFG = json.load(open(MET_DIR / "threshold_config.json"))
METRICS = json.load(open(MET_DIR / "metrics.json"))
SHAP_INSIGHTS = json.load(open(MET_DIR / "shap_insights.json"))

THRESHOLD = THRESHOLD_CFG["optimal_threshold"]
DEFAULT_THRESHOLD = THRESHOLD_CFG.get("default_threshold", 0.5)
logger.info(f"Loaded XGBoost model. Threshold={THRESHOLD:.4f}")

# ---------- Define raw Telco schema ----------
RAW_TELCO_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

# ---------- Pydantic models ----------
class CustomerInput(BaseModel):
    """Raw Telco customer record (same schema as Kaggle test.csv minus 'id')."""
    gender: str = Field(..., description="Male or Female")
    SeniorCitizen: int = Field(..., description="0 or 1")
    Partner: str = Field(..., description="Yes or No")
    Dependents: str = Field(..., description="Yes or No")
    tenure: int = Field(..., ge=0, le=120, description="Months")
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: str | float = ""  # raw has empty strings

class BatchInput(BaseModel):
    customers: List[CustomerInput]
    threshold: Optional[float] = None

class RawVectorInput(BaseModel):
    """Already-processed 54-dim feature vector matching FEATURE_NAMES."""
    features: List[float]
    threshold: Optional[float] = None

class PredictionResponse(BaseModel):
    churn_probability: float
    churn_label: int
    threshold_used: float
    risk_tier: str
    customer_id: Optional[str] = None
    top_drivers: Optional[List[Dict[str, Any]]] = None
    model_version: str
    latency_ms: float

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    summary: Dict[str, Any]

# ---------- Helpers ----------
def risk_tier(p: float) -> str:
    if p >= 0.7:  return "CRITICAL"
    if p >= 0.4:  return "HIGH"
    if p >= 0.15: return "MEDIUM"
    return "LOW"

MODEL_VERSION = "xgboost-v1.0.0"

def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the feature engineering from the M1 notebook:
       - num_services: count of subscribed add-on services
       - charges_diff: TotalCharges - (tenure * MonthlyCharges)
       - is_new_customer: 1 if tenure <= 6 else 0
       - tenure_group: bucket label
    """
    df = df.copy()
    # Coerce numerics
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)

    # num_services: count of Yes across the 6 add-on services + phone/internet
    service_cols = ["PhoneService","MultipleLines","InternetService","OnlineSecurity",
                    "OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
    def count_services(row):
        n = 0
        for c in service_cols:
            v = row.get(c, "No")
            if v == "Yes":
                n += 1
            elif c == "InternetService" and v in ("DSL","Fiber optic"):
                n += 1
            elif c == "MultipleLines" and v == "Yes":
                n += 0  # already counted via PhoneService
        return n
    df["num_services"] = df.apply(count_services, axis=1)

    # charges_diff: residual after tenure*monthly
    df["charges_diff"] = df["TotalCharges"] - df["tenure"] * df["MonthlyCharges"]

    # is_new_customer
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)

    # tenure_group: must match the notebook's bucket scheme
    # Buckets observed in feature_names: 0-12, 13-24, 25-48, 49-60, 61-72
    def tenure_bucket(t):
        if t <= 12:   return "0-12"
        if t <= 24:   return "13-24"
        if t <= 48:   return "25-48"
        if t <= 60:   return "49-60"
        return "61-72"
    df["tenure_group"] = df["tenure"].apply(tenure_bucket)

    # SeniorCitizen stays as int 0/1
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce").fillna(0).astype(int)
    return df

def _to_df(customer: CustomerInput) -> pd.DataFrame:
    """Convert a single CustomerInput into a 1-row DataFrame with engineered features."""
    rec = customer.model_dump()
    # TotalCharges may arrive as "" or as a string from the API
    if rec.get("TotalCharges") in ("", None):
        rec["TotalCharges"] = 0.0
    else:
        try:
            rec["TotalCharges"] = float(rec["TotalCharges"])
        except (TypeError, ValueError):
            rec["TotalCharges"] = 0.0
    df = pd.DataFrame([rec])
    return _engineer_features(df)

def _preprocess(df: pd.DataFrame) -> np.ndarray:
    """Apply the saved ColumnTransformer pipeline; return 54-dim vector."""
    X = PIPELINE.transform(df)
    if hasattr(X, "toarray"):
        X = X.toarray()
    return X

def _top_drivers(features: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
    """Quick feature contribution proxy: signed |importance| × feature value."""
    try:
        importances = MODEL.feature_importances_
    except AttributeError:
        return []
    signed = features * importances
    top_idx = np.argsort(-np.abs(signed))[:top_k]
    out = []
    for i in top_idx:
        fname = FEATURE_NAMES[i].replace("num__","").replace("cat__","")
        out.append({
            "feature": fname,
            "value": float(features[i]),
            "contribution_score": float(signed[i]),
            "direction": "increases churn" if signed[i] > 0 else "decreases churn",
        })
    return out

# ---------- FastAPI app ----------
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Production scoring service for the Telco churn model (Milestone 3).",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": MODEL is not None,
            "model_version": MODEL_VERSION, "time": time.time()}

@app.get("/metadata")
def metadata():
    return {
        "model_version": MODEL_VERSION,
        "model_type": "XGBClassifier",
        "n_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "optimal_threshold": THRESHOLD,
        "default_threshold": DEFAULT_THRESHOLD,
        "val_metrics": METRICS.get("xgboost", {}),
        "top_features_shap": SHAP_INSIGHTS.get("top_features_shap", []),
        "business_assumptions": THRESHOLD_CFG.get("business_assumptions", {}),
    }

@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput):
    t0 = time.time()
    try:
        df = _to_df(customer)
        X = _preprocess(df)
        prob = float(MODEL.predict_proba(X)[0, 1])
        threshold = THRESHOLD
        label = int(prob >= threshold)
        drivers = _top_drivers(X[0], top_k=3)
        latency = (time.time() - t0) * 1000
        return PredictionResponse(
            churn_probability=prob,
            churn_label=label,
            threshold_used=threshold,
            risk_tier=risk_tier(prob),
            top_drivers=drivers,
            model_version=MODEL_VERSION,
            latency_ms=latency,
        )
    except Exception as e:
        logger.exception("predict failed")
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Prediction failed: {e}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchInput):
    t0 = time.time()
    threshold = payload.threshold or THRESHOLD
    if not payload.customers:
        raise HTTPException(status_code=400, detail="No customers provided")
    try:
        # Build a single DataFrame, transform once, predict once
        rows = []
        for c in payload.customers:
            rec = c.model_dump()
            if rec.get("TotalCharges") in ("", None):
                rec["TotalCharges"] = 0.0
            else:
                try: rec["TotalCharges"] = float(rec["TotalCharges"])
                except: rec["TotalCharges"] = 0.0
            rows.append(rec)
        df = pd.DataFrame(rows)
        df = _engineer_features(df)
        X = PIPELINE.transform(df)
        if hasattr(X, "toarray"):
            X = X.toarray()
        probs = MODEL.predict_proba(X)[:, 1]
        labels = (probs >= threshold).astype(int)
        preds = []
        for i, (p, l) in enumerate(zip(probs, labels)):
            preds.append(PredictionResponse(
                churn_probability=float(p), churn_label=int(l),
                threshold_used=threshold, risk_tier=risk_tier(p),
                customer_id=str(i), model_version=MODEL_VERSION, latency_ms=0.0,
            ))
        total_latency = (time.time() - t0) * 1000
        summary = {
            "n": len(preds),
            "n_churn_predicted": int(sum(labels)),
            "avg_probability": float(np.mean(probs)),
            "max_probability": float(np.max(probs)),
            "total_latency_ms": total_latency,
            "throughput_per_sec": len(preds) / max(total_latency / 1000, 1e-6),
        }
        return BatchPredictionResponse(predictions=preds, summary=summary)
    except Exception as e:
        logger.exception("batch predict failed")
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {e}")

@app.post("/predict/raw", response_model=PredictionResponse)
def predict_raw(payload: RawVectorInput):
    """Score a pre-processed 54-dim vector directly (skips the pipeline)."""
    t0 = time.time()
    if len(payload.features) != len(FEATURE_NAMES):
        raise HTTPException(status_code=400,
            detail=f"Expected {len(FEATURE_NAMES)} features, got {len(payload.features)}")
    X = np.array(payload.features, dtype=float).reshape(1, -1)
    prob = float(MODEL.predict_proba(X)[0, 1])
    threshold = payload.threshold or THRESHOLD
    label = int(prob >= threshold)
    drivers = _top_drivers(X[0], top_k=3)
    return PredictionResponse(
        churn_probability=prob, churn_label=label,
        threshold_used=threshold, risk_tier=risk_tier(prob),
        top_drivers=drivers, model_version=MODEL_VERSION,
        latency_ms=(time.time() - t0) * 1000,
    )

@app.get("/")
def root():
    return {"service": "Customer Churn Prediction API",
            "version": MODEL_VERSION,
            "docs": "/docs",
            "endpoints": ["/health", "/metadata", "/predict", "/predict/batch", "/predict/raw"]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
