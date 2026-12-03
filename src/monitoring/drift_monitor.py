"""
Milestone 4 — Drift monitor module (importable; reusable in production).

Usage:
    from src.monitoring.drift_monitor import DriftMonitor
    dm = DriftMonitor(reference_path="data/processed/val_processed.npz",
                       feature_names_path="data/processed/feature_names.json")
    report = dm.evaluate(current_X)
    if report["retrain_decision"]["should_retrain"]:
        ...  # trigger retraining pipeline
"""
from __future__ import annotations
import json, time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Union
import numpy as np
import pandas as pd
from scipy import stats


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index for a numeric feature.
    PSI < 0.10 = no drift; 0.10-0.25 = minor; > 0.25 = major.
    """
    eps = 1e-6
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_p = (ref_counts + eps) / (ref_counts.sum() + eps * len(ref_counts))
    cur_p = (cur_counts + eps) / (cur_counts.sum() + eps * len(cur_counts))
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


@dataclass
class FeatureDrift:
    feature: str
    psi: float
    ks_statistic: float
    p_value: float
    drift_severity: str   # "none" | "minor" | "major"
    retrain_trigger: bool


class DriftMonitor:
    """Production drift monitor.

    Holds a reference distribution and evaluates new data against it.
    The retrain trigger fires when:
        - any single feature has major drift (PSI >= psi_alert), OR
        - >= `min_drift_features_for_retrain` features have minor drift, OR
        - the model's AUC on labeled recent data drops by >= `auc_drop_alert`.
    """

    def __init__(self,
                 reference_X: Optional[np.ndarray] = None,
                 feature_names: Optional[List[str]] = None,
                 reference_path: Optional[str] = None,
                 feature_names_path: Optional[str] = None,
                 psi_warn: float = 0.10,
                 psi_alert: float = 0.25,
                 min_drift_features_for_retrain: int = 5,
                 auc_drop_alert: float = 0.03):
        self.psi_warn = psi_warn
        self.psi_alert = psi_alert
        self.min_drift_features_for_retrain = min_drift_features_for_retrain
        self.auc_drop_alert = auc_drop_alert

        if reference_path is not None:
            data = np.load(reference_path)
            reference_X = data["X"]
        if feature_names_path is not None:
            feature_names = json.load(open(feature_names_path))
        if reference_X is None or feature_names is None:
            raise ValueError("Must supply reference_X+feature_names or paths")
        self.reference_X = reference_X
        self.feature_names = feature_names[:reference_X.shape[1]]
        # Pre-filter degenerate (zero-variance) features
        self._std = reference_X.std(axis=0)

    def evaluate(self, current_X: np.ndarray,
                  current_y: Optional[np.ndarray] = None,
                  model_auc_reference: Optional[float] = None,
                  model_predict_fn=None) -> Dict:
        """Evaluate drift on a current batch. Returns a report dict."""
        results: List[FeatureDrift] = []
        for i, fname in enumerate(self.feature_names):
            if self._std[i] < 1e-9:
                continue
            ref = self.reference_X[:, i]
            cur = current_X[:, i]
            if cur.std() < 1e-9:
                continue
            p = psi(ref, cur)
            try:
                ks_stat, ks_p = stats.ks_2samp(ref, cur)
            except Exception:
                ks_stat, ks_p = 0.0, 1.0
            if p >= self.psi_alert:
                sev, trigger = "major", True
            elif p >= self.psi_warn:
                sev, trigger = "minor", True
            else:
                sev, trigger = "none", False
            results.append(FeatureDrift(
                feature=fname.replace("num__","").replace("cat__",""),
                psi=p, ks_statistic=float(ks_stat), p_value=float(ks_p),
                drift_severity=sev, retrain_trigger=trigger,
            ))

        drift_df = pd.DataFrame([asdict(r) for r in results])
        n_major = int((drift_df["drift_severity"] == "major").sum()) if len(drift_df) else 0
        n_minor = int((drift_df["drift_severity"] == "minor").sum()) if len(drift_df) else 0
        n_trigger = int(drift_df["retrain_trigger"].sum()) if len(drift_df) else 0

        # Performance drift check
        perf_drop = None
        should_retrain_perf = False
        if (current_y is not None and model_predict_fn is not None
                and model_auc_reference is not None):
            from sklearn.metrics import roc_auc_score
            probs = model_predict_fn(current_X)
            current_auc = float(roc_auc_score(current_y, probs))
            perf_drop = float(model_auc_reference - current_auc)
            should_retrain_perf = perf_drop >= self.auc_drop_alert

        should_retrain = bool(
            n_major >= 1
            or n_trigger >= self.min_drift_features_for_retrain
            or should_retrain_perf
        )

        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "summary": {
                "n_features_checked": len(drift_df),
                "n_major_drift": n_major,
                "n_minor_drift": n_minor,
                "n_retrain_triggers": n_trigger,
                "performance_auc_drop": perf_drop,
                "performance_retrain_triggered": should_retrain_perf,
                "global_retrain_recommended": should_retrain,
                "reference_set_size": int(len(self.reference_X)),
                "current_set_size": int(len(current_X)),
            },
            "top_drifted_features": drift_df.sort_values("psi", ascending=False)
                                              .head(10).to_dict(orient="records")
                                              if len(drift_df) else [],
            "retrain_decision": {
                "should_retrain": should_retrain,
                "reason": (
                    f"{n_major} major + {n_minor} minor drift features; "
                    f"performance AUC drop={perf_drop}" if perf_drop is not None
                    else f"{n_major} major + {n_minor} minor drift features"
                ),
                "recommended_action": (
                    "Trigger automated retraining pipeline; alert MLOps team"
                    if should_retrain else
                    "No action required; monitor next window"
                ),
            },
        }


if __name__ == "__main__":
    # Smoke test (run: python -m src.monitoring.drift_monitor)
    ROOT = Path(__file__).resolve().parents[2]
    dm = DriftMonitor(
        reference_path=str(ROOT / "data/processed/val_processed.npz"),
        feature_names_path=str(ROOT / "data/processed/feature_names.json"),
    )
    # Simulate drifted data
    va = np.load(ROOT / "data/processed/val_processed.npz")
    X_va = va["X"]
    X_drifted = X_va.copy()
    RNG = np.random.default_rng(123)
    mi = dm.feature_names.index("num__MonthlyCharges")
    X_drifted[:, mi] = X_drifted[:, mi] * 1.15 + RNG.normal(0, 3, len(X_drifted))
    report = dm.evaluate(X_drifted)
    print(json.dumps(report["summary"], indent=2))
    print("Should retrain:", report["retrain_decision"]["should_retrain"])
