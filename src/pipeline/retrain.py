"""
Milestone 4 — Automated retraining pipeline & strategy.

Defines the retraining decision policy, the retraining job, and a CLI to
trigger retraining from drift-monitor output.

Usage (CLI):
    python -m src.pipeline.retrain --drift-report metrics/m4_drift_report.json
    python -m src.pipeline.retrain --force    # ignore drift, retrain anyway
"""
from __future__ import annotations
import argparse, json, time, joblib, subprocess, sys
from pathlib import Path
from typing import Optional, Dict
import numpy as np
import mlflow
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
MDL  = ROOT / "models"
MLFLOW_DIR = ROOT / "mlflow"

TRACK_URI = f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"


def evaluate_retrain_decision(drift_report_path: Optional[str] = None,
                               force: bool = False) -> Dict:
    """Decide whether to retrain. Returns a decision dict."""
    if force:
        return {"should_retrain": True, "reason": "Forced retrain via CLI flag",
                "drift_summary": None}
    if drift_report_path is None:
        return {"should_retrain": False,
                "reason": "No drift report provided; skipping",
                "drift_summary": None}
    report = json.load(open(drift_report_path))
    decision = report.get("retrain_decision", {})
    return {
        "should_retrain": bool(decision.get("should_retrain", False)),
        "reason": decision.get("reason", "Unknown"),
        "drift_summary": report.get("summary", {}),
    }


def retrain_model(train_X: np.ndarray, train_y: np.ndarray,
                   val_X: np.ndarray, val_y: np.ndarray,
                   feature_names: list,
                   model_name: str = "xgboost") -> Dict:
    """Retrain the production model on new data; log to MLflow; register."""
    mlflow.set_tracking_uri(TRACK_URI)
    mlflow.set_experiment("churn_prediction_v1")

    if model_name == "xgboost":
        model = xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.7, min_child_weight=10,
            reg_lambda=1.0, tree_method="hist", eval_metric="auc",
            n_jobs=-1, random_state=42, use_label_encoder=False,
        )
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=120, max_depth=10, min_samples_leaf=80,
            n_jobs=-1, random_state=42, class_weight="balanced_subsample")
    elif model_name == "gradient_boosting":
        model = GradientBoostingClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.1,
            subsample=0.85, random_state=42)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    t0 = time.time()
    # 3-fold CV
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    cv_auc = cross_val_score(model, train_X, train_y, cv=skf,
                              scoring="roc_auc", n_jobs=-1)
    model.fit(train_X, train_y)
    train_time = time.time() - t0

    prob = model.predict_proba(val_X)[:, 1]
    val_roc_auc = float(roc_auc_score(val_y, prob))
    val_pr_auc  = float(average_precision_score(val_y, prob))

    with mlflow.start_run(run_name=f"retrain_{model_name}_{int(time.time())}") as run:
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("retrain_trigger", "drift" if not None else "manual")
        mlflow.log_param("train_size", len(train_X))
        mlflow.log_param("val_size", len(val_X))
        mlflow.log_metric("cv_roc_auc_mean", float(cv_auc.mean()))
        mlflow.log_metric("cv_roc_auc_std",  float(cv_auc.std()))
        mlflow.log_metric("val_roc_auc", val_roc_auc)
        mlflow.log_metric("val_pr_auc",  val_pr_auc)
        mlflow.log_metric("train_time_sec", float(train_time))
        try:
            if model_name == "xgboost":
                mlflow.xgboost.log_model(model, artifact_path="model")
            else:
                mlflow.sklearn.log_model(model, artifact_path="model")
        except Exception as e:
            print(f"  warn: log_model failed: {e}")
        run_id = run.info.run_id

    return {
        "model": model,
        "run_id": run_id,
        "val_roc_auc": val_roc_auc,
        "val_pr_auc": val_pr_auc,
        "cv_roc_auc_mean": float(cv_auc.mean()),
        "train_time_sec": float(train_time),
    }


def main():
    ap = argparse.ArgumentParser(description="Milestone 4 — Automated retraining")
    ap.add_argument("--drift-report", default=str(ROOT / "metrics" / "m4_drift_report.json"))
    ap.add_argument("--force", action="store_true", help="Force retrain even without drift")
    ap.add_argument("--model", default="xgboost", choices=["xgboost","random_forest","gradient_boosting"])
    args = ap.parse_args()

    decision = evaluate_retrain_decision(args.drift_report, args.force)
    print(f"Retrain decision: {decision['should_retrain']}")
    print(f"Reason: {decision['reason']}")
    if not decision["should_retrain"]:
        print("Skipping retraining.")
        return

    # Load data (in production: load fresh batch from warehouse)
    print("\nLoading data for retraining...")
    tr = np.load(PROC / "train_processed.npz")
    va = np.load(PROC / "val_processed.npz")
    X_tr, y_tr = tr["X"], tr["y"]
    X_va, y_va = va["X"], va["y"]
    feature_names = json.load(open(PROC / "feature_names.json"))
    feature_names = feature_names[:X_tr.shape[1]]

    # Subsample for speed
    RNG = np.random.default_rng(42)
    idx = RNG.choice(len(X_tr), size=40_000, replace=False)
    X_tr_s, y_tr_s = X_tr[idx], y_tr[idx]

    print(f"Retraining {args.model}...")
    result = retrain_model(X_tr_s, y_tr_s, X_va, y_va, feature_names, model_name=args.model)
    print(f"\nRetraining complete:")
    print(f"  Run ID:        {result['run_id']}")
    print(f"  Val ROC-AUC:   {result['val_roc_auc']:.4f}")
    print(f"  Val PR-AUC:    {result['val_pr_auc']:.4f}")
    print(f"  CV ROC-AUC:    {result['cv_roc_auc_mean']:.4f}")
    print(f"  Train time:    {result['train_time_sec']:.1f}s")

    # Save the new model (with backup of the old)
    old_model_path = MDL / "best_model.pkl"
    backup_path = MDL / f"best_model_backup_{int(time.time())}.pkl"
    if old_model_path.exists():
        old_model_path.rename(backup_path)
        print(f"  Backed up old model to {backup_path.name}")
    joblib.dump(result["model"], old_model_path)
    print(f"  Saved new model to {old_model_path}")


if __name__ == "__main__":
    main()
