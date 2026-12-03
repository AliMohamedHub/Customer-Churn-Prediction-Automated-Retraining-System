# Customer Churn Prediction & Automated Retraining System

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Production%20Model-189FDD?logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **End-to-end, production-grade machine learning system for telecom customer churn** — from data ingestion and EDA, through model training and evaluation, to a FastAPI scoring service, a Streamlit business dashboard, drift monitoring, MLflow experiment tracking, and automated retraining.

**Project type:** DEPI (Digital Egypt Pioneers Initiative) Machine Learning capstone
**Domain:** Telecommunications / subscription business
**Task:** Binary classification (will this customer churn?)
**Final production model:** XGBoost
**Validation ROC-AUC:** 0.9112 · **PR-AUC:** 0.7430 · **CV ROC-AUC:** 0.9505
**Business-optimal threshold:** 0.060 · **Expected net value:** ~$3.79M on the validation cohort

---

## Performance Snapshot

Metrics are read from `metrics/metrics.json` and `metrics/threshold_config.json`.

| Metric | Value |
|---|---|
| Validation ROC-AUC | **0.9112** |
| Validation PR-AUC | **0.7430** |
| 3-fold CV ROC-AUC | **0.9505** |
| Recall @ threshold 0.060 | **97.41%** |
| Precision @ threshold 0.060 | **40.42%** |
| Expected net value (validation) | **$3,785,740** |
| XGBoost training time | **3.6 s** |

## Visual Preview

| Model comparison | ROC / PR curves |
|---|---|
| ![Model comparison](figures/m2/m2_model_comparison.png) | ![ROC and PR curves](figures/m2/m2_roc_pr_curves.png) |
| **SHAP summary** | **Drift detection** |
| ![SHAP summary](figures/m2/m2_shap_summary.png) | ![Drift detection](figures/m4/m4_drift_detection.png) |

## Quickstart

```bash
git clone https://github.com/AliMohamedHub/Customer-Churn-Prediction-Automated-Retraining-System.git
cd Customer-Churn-Prediction-Automated-Retraining-System
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Score customers
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Business dashboard (second terminal)
streamlit run src/dashboard/app.py --server.port 8501
```

The production model, preprocessing pipeline, feature schema, metrics, and
dashboard assets are committed, so the API and dashboard run immediately after
cloning. The raw CSVs (`data/raw/*.csv`) and processed arrays
(`data/processed/*.npz`) are excluded from Git; see
[Datasets](#4-datasets) to fetch the data and regenerate the processed files
needed for drift detection and retraining.

---

## Table of Contents

1. [Project at a Glance](#1-project-at-a-glance)
2. [Business Problem](#2-business-problem)
3. [Repository Structure](#3-repository-structure)
4. [Datasets](#4-datasets)
5. [End-to-End Architecture](#5-end-to-end-architecture)
6. [Milestone 1 — Data Collection, EDA & Preprocessing](#6-milestone-1--data-collection-eda--preprocessing)
7. [Milestone 2 — Model Development & Evaluation](#7-milestone-2--model-development--evaluation)
8. [Milestone 3 — Advanced Techniques & API Serving](#8-milestone-3--advanced-techniques--api-serving)
9. [Milestone 4 — MLOps, Drift Monitoring & Dashboard](#9-milestone-4--mlops-drift-monitoring--dashboard)
10. [Milestone 5 — Final Deliverables](#10-milestone-5--final-deliverables)
11. [Final Model Card](#11-final-model-card)
12. [Artifacts & Configuration Reference](#12-artifacts--configuration-reference)
13. [How to Run the Project](#13-how-to-run-the-project)
14. [API Reference](#14-api-reference)
15. [Dashboard Guide](#15-dashboard-guide)
16. [Key Findings & Business Impact](#16-key-findings--business-impact)
17. [Limitations & Known Issues](#17-limitations--known-issues)
18. [Future Roadmap](#18-future-roadmap)
19. [Appendix A — Raw Data Dictionary](#appendix-a--raw-data-dictionary)
20. [Appendix B — Full 54-Feature Schema](#appendix-b--full-54-feature-schema)
21. [Appendix C — Glossary](#appendix-c--glossary)

---

## 1. Project at a Glance

| Item | Detail |
|---|---|
| **Problem** | Predict which telecom customers are likely to churn so retention teams can act before they leave |
| **Dataset** | Kaggle "Tabular Churn" playground dataset (synthetic augmentation of the IBM Telco Customer Churn dataset) |
| **Raw data** | 594,194 training rows × 21 columns; 254,655 unlabeled test rows |
| **Final feature count** | 54 (6 numeric + 48 one-hot encoded) |
| **Class imbalance** | ~3.4 : 1 (77.48% no-churn / 22.52% churn) in the validation set |
| **Imbalance handling** | SMOTE applied to the training split only |
| **Candidate models** | Random Forest, Gradient Boosting, XGBoost, stacked ensemble, Logistic Regression, LightGBM (alternate lineage) |
| **Production model** | XGBoost (`XGBClassifier`) |
| **Serving** | FastAPI + Uvicorn, Docker-ready |
| **Dashboard** | Streamlit, 5 interactive pages |
| **Tracking** | MLflow with SQLite backend + model registry |
| **Monitoring** | PSI + Kolmogorov–Smirnov drift detection, automated retraining triggers |
| **Deliverables** | Notebook, reports (DOCX), presentation (PPTX/PDF), charts, API, dashboard, model artifacts |

### One-paragraph summary

This project builds a complete churn prediction system across five milestones. **M1** ingests and audits the Telco data, performs leakage-safe preprocessing (train/validation split before any fitting, SMOTE only on training data), and produces 54 model-ready features. **M2** trains and compares several model families, tunes the decision threshold against business economics, and selects XGBoost as the production model. **M3** serves the model through a FastAPI REST API with single, batch, and raw-vector endpoints. **M4** adds drift detection (PSI/KS), an automated retraining pipeline with MLflow tracking, and a Streamlit dashboard for business stakeholders. **M5** packages the reports, presentation, and final documentation.

---

## 2. Business Problem

Customer churn is the largest preventable revenue leak for subscription businesses. Acquiring a new customer typically costs **5–25×** more than retaining an existing one. The system's objective is twofold:

1. **Rank customers by churn risk** so retention teams can prioritize outreach.
2. **Optimize the decision threshold against asymmetric costs**, because missing a real churner is far more expensive than making an unnecessary retention offer.

### Cost model used for threshold optimization

| Event | Cost / Value |
|---|---|
| Successful retention of a churner | **+$200** saved customer value |
| Retention intervention (offer, call, discount) | **−$20** per customer contacted |
| Missed churner (false negative) | **−$200** lost value |

Expected value at a given threshold:

```
EV = TP × ($200 − $20) − FP × $20 − FN × $200
```

Because a saved churner is worth 10× the cost of an intervention, the economically optimal threshold is **much lower than 0.5** — the final model uses **0.060**.

> **Note:** An earlier project variant (`experiments/alternate_lineage/`) used a different cost assumption — **$200 per missed churner** and **$50 per false alarm** — and optimized **F2 score** at a threshold of **~0.20**. Both lineages are documented in this README.

---

## 3. Repository Structure

```
DEPI_Project/
│
├── data/
│   ├── raw/                                 # Kaggle Telco churn dataset
│   │   ├── train.csv                        (594,194 rows, labeled)
│   │   ├── test.csv                         (254,655 rows, unlabeled)
│   │   └── sample_submission.csv
│   ├── processed/                           # Model-ready features (single copy)
│   │   ├── train_processed.npz              # SMOTE-balanced training features
│   │   ├── val_processed.npz                # Realistic validation features
│   │   ├── kaggle_test_processed.npz        # Encoded test features
│   │   └── feature_names.json               # Ordered 54 feature names
│   └── artifacts/
│       └── preprocessing_pipeline.joblib    # Fitted ColumnTransformer
│
├── notebooks/
│   ├── 01_data_pipeline.ipynb               # Milestone 1 pipeline
│   └── 02_eda_kaggle.ipynb                  # Exploratory data analysis
│
├── src/
│   ├── api/
│   │   ├── main.py                          # FastAPI scoring service
│   │   └── client.py                        # Python client for the API
│   ├── dashboard/
│   │   └── app.py                           # Streamlit dashboard (5 pages)
│   ├── monitoring/
│   │   └── drift_monitor.py                 # Reusable PSI/KS drift monitor
│   └── pipeline/
│       └── retrain.py                       # Automated retraining pipeline
│
├── models/
│   ├── best_model.pkl                       # Production XGBoost model (~0.65 MB)
│   ├── all_models.pkl                       # All trained candidate models (~18 MB)
│   └── ensemble_model.pkl                   # Weighted ensemble bundle (~3.9 MB)
│
├── mlflow/
│   ├── mlflow.db                            # MLflow SQLite tracking store
│   └── model/
│       ├── model.ubj                        # XGBoost UBJ model
│       ├── MLmodel                          # MLflow model metadata
│       ├── conda.yaml                       # MLflow conda environment
│       ├── python_env.yaml                  # MLflow virtualenv spec
│       └── requirements.txt                 # MLflow pinned requirements
│
├── metrics/
│   ├── metrics.json                         # RF / GB / XGB / ensemble metrics
│   ├── threshold_config.json                # Optimal threshold + business assumptions
│   ├── feature_importance.json              # XGBoost top-20 gain importance
│   ├── xgboost_feature_importance.json
│   ├── random_forest_feature_importance.json
│   ├── gradient_boosting_feature_importance.json
│   ├── shap_insights.json                   # Top-10 SHAP features
│   ├── m1_eda_insights.json                 # EDA statistics & findings
│   ├── m2_eval_insights.json                # Model evaluation summary
│   └── m4_drift_report.json                 # Latest drift analysis
│
├── figures/
│   ├── m1/                                  # EDA charts
│   ├── m2/                                  # Model evaluation charts
│   ├── m4/                                  # Drift charts
│   └── notebooks/                           # Charts regenerated by notebooks
│
├── reports/
│   ├── M1_EDA_Report.docx
│   ├── M2_Evaluation_Report.docx
│   ├── M5_Final_Report.docx
│   └── M5_Final_Presentation.pptx / .pdf
│
├── docs/
│   └── DEMO_GUIDE.md                        # Step-by-step live demo instructions
│
├── docker/
│   └── Dockerfile                           # Container image for the API
│
├── experiments/
│   └── alternate_lineage/                   # Earlier LightGBM / ensemble lineage
│       ├── m2_lean.py                       # LR + XGBoost + LightGBM training/eval
│       ├── m3_advanced.py                   # Ensembles, permutation importance, docs
│       ├── m4_mlops.py                      # Drift analysis + HTML dashboard + docs
│       ├── docs/
│       │   ├── Alternate_Final_Report.docx
│       │   ├── EDA_Report.md
│       │   └── Preprocessing_Pipeline_Documentation.md
│       └── outputs/                         # Generated by the scripts above
│
├── .dockerignore
├── requirements.txt                         # Python dependencies
└── README.md                                # This file
```

### Which folder should I use?

| Goal | Use |
|---|---|
| Understand the final production system | `src/`, `models/`, `data/processed/` |
| Read the polished reports and presentation | `reports/` |
| Study the detailed M1 reasoning (leakage-safe pipeline) | `notebooks/01_data_pipeline.ipynb` |
| See the LightGBM / weighted-ensemble alternative | `experiments/alternate_lineage/` |
| Run the scoring API | `src/api/main.py` |
| Run the business dashboard | `src/dashboard/app.py` |

---

## 4. Datasets

### Primary dataset — `data/raw/` (Kaggle Tabular Churn)

A synthetic augmentation of the well-known **IBM Telco Customer Churn** dataset, designed to mirror a merged CRM + billing + usage-log extract.

| Property | Value |
|---|---|
| `train.csv` | 594,194 rows × 21 columns (includes `id` and `Churn`) |
| `test.csv` | 254,655 rows × 20 columns (no `Churn`) |
| `sample_submission.csv` | `id, Churn` |
| Missing values | 0 |
| Duplicate rows (excluding `id`) | 0 |
| `tenure` range | 1–72 months |
| `MonthlyCharges` range | $18.25 – $118.75 |
| `TotalCharges` range | $18.80 – $8,684.80 |
| Target balance | ~77.48% No Churn / ~22.52% Churn (3.4:1) |

**Split protocol:** stratified 80/20 train/validation split with `random_state=42`:

| Split | Rows | Churn rate |
|---|---|---|
| Training (raw) | 475,355 | 22.52% |
| Training (after SMOTE) | 736,602 | 50.00% |
| Validation | 118,839 | 22.52% (untouched) |
| Kaggle test | 254,655 | unknown |

### Downloading the dataset (not committed)

The raw CSVs are intentionally excluded from version control because
`train.csv` alone is ~77 MB. Download the three files from the Kaggle
"Tabular Churn" dataset page (search **`telco customer churn`** on
<https://www.kaggle.com/datasets>) and place them here:

```
data/raw/
├── train.csv
├── test.csv
└── sample_submission.csv
```

If you use the Kaggle CLI:

```bash
kaggle datasets download -d <dataset-slug> -p data/raw --unzip
```

Then regenerate the processed artifacts and feature schema (needed for drift
detection, retraining, and reproducing the training pipeline):

```bash
jupyter nbconvert --to notebook --execute notebooks/01_data_pipeline.ipynb --output 01_data_pipeline.ipynb
```

This writes `data/processed/*.npz`, `data/processed/feature_names.json`, and
`data/artifacts/preprocessing_pipeline.joblib`. The small
`feature_names.json` and `preprocessing_pipeline.joblib` are committed for
convenience, while the large `.npz` arrays are not.

---

## 5. End-to-End Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                              DATA LAYER                                      │
│  CSV / SQL warehouse / Azure Blob  →  Telco schema (19 raw features + label) │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                          PREPROCESSING LAYER                                 │
│  Stratified 80/20 split (BEFORE any fitting)                                 │
│  Stateless feature engineering: num_services, charges_diff,                  │
│                                 is_new_customer, tenure_group                │
│  ColumnTransformer: median impute + StandardScaler (numeric)                 │
│                     most-frequent impute + OneHotEncoder (categorical)       │
│  SMOTE (training fold only)  →  54-dimensional feature matrix                │
│  Persisted: preprocessing_pipeline.joblib + feature_names.json               │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                            MODELING LAYER                                    │
│  Random Forest · Gradient Boosting · XGBoost · Stacked Ensemble              │
│  3-fold stratified CV · business-aware threshold optimization                │
│  Winner: XGBoost  →  best_model.pkl                                          │
│  Tracking: MLflow (experiment churn_prediction_v1, registry churn_xgboost_prod)│
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                            SERVING LAYER                                     │
│  FastAPI + Uvicorn                                                           │
│  GET /health · GET /metadata · POST /predict · /predict/batch · /predict/raw │
│  Docker image (python:3.12-slim)                                             │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                          MONITORING LAYER                                    │
│  PSI + KS drift detection per feature                                        │
│  Trigger policy: 1+ major (PSI ≥ 0.25) OR 5+ minor (PSI ≥ 0.10)              │
│                  OR AUC drop ≥ 0.03                                          │
│  Automated retraining → MLflow log → champion/challenger → promote/rollback  │
└───────────────────────────────────┬──────────────────────────────────────────┘
                                    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                          PRESENTATION LAYER                                  │
│  Streamlit dashboard: KPI · Segments · Feature Importance · Drift · Scorer   │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Layer contracts

| Layer | Input | Output | Contract |
|---|---|---|---|
| Data | Raw CSV/warehouse | Telco-schema DataFrame | 19 raw columns |
| Preprocessing | Raw DataFrame | 54-dim numeric matrix | `ColumnTransformer.transform()` |
| Modeling | Feature matrix | Probability + label | `predict_proba` |
| Serving | JSON customer record | JSON prediction | REST / Pydantic schema |
| Monitoring | Reference + current batch | Drift report JSON | `DriftMonitor.evaluate()` |
| Presentation | Artifacts + reports | Interactive UI | Streamlit pages |

---

## 6. Milestone 1 — Data Collection, EDA & Preprocessing

**Key files:** `notebooks/01_data_pipeline.ipynb`, `experiments/alternate_lineage/docs/EDA_Report.md`, `experiments/alternate_lineage/docs/Preprocessing_Pipeline_Documentation.md`

### 6.1 Guiding principle

> Any computation that **learns** a statistic from data — a mean, a standard deviation, a category set, or a SMOTE neighborhood — may only learn it from the **training split**.

The split happens **first**, before EDA and before any `.fit()` call. This makes the validation score trustworthy rather than optimistic.

### 6.2 Pipeline order

```
Raw data (train.csv, test.csv)
        │
        ▼
Stratified 80/20 split (random_state=42)   ← FIRST
        │
        ├── X_train, y_train ──► EDA ──► Feature engineering (stateless)
        │                                      │
        │                                      ▼
        │                         ColumnTransformer.fit_transform()
        │                         (impute + scale + one-hot)
        │                                      │
        │                                      ▼
        │                         SMOTE.fit_resample()  (train only)
        │                                      │
        │                                      ▼
        │                         X_train_processed (balanced, 736,602 × 54)
        │
        └── X_val, y_val ──► Feature engineering (same function)
                                   │
                                   ▼
                         ColumnTransformer.transform()   ← reuse, never refit
                                   │
                                   ▼
                         X_val_processed (real 22.52% churn, untouched)
```

### 6.3 Feature engineering (4 stateless features)

| Feature | Definition | Rationale |
|---|---|---|
| `num_services` | Count of subscribed add-on services (phone, internet, security, backup, protection, support, streaming) | Higher embeddedness → lower churn |
| `charges_diff` | `TotalCharges − tenure × MonthlyCharges` | Residual proxy for downgrades, credits, or plan changes |
| `is_new_customer` | `1` if `tenure ≤ 6` else `0` | First months are the highest-risk window |
| `tenure_group` | Buckets: `0-12`, `13-24`, `25-48`, `49-60`, `61-72` | Captures the non-linear tenure effect for tree models |

A `MonthlyCharges / TotalCharges` ratio feature was **considered and rejected** due to near-collinearity with `1/tenure` and numerical instability at low tenure.

### 6.4 Numeric preprocessing

```python
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
])
```

| Decision | Choice | Why |
|---|---|---|
| Imputation | Median | Robust to skew/outliers (e.g. `TotalCharges` long tail); inert today (0 missing) but defensive for production drift |
| Scaling | StandardScaler | Keeps Logistic Regression coefficients comparable; harmless for tree models, so one shared pipeline serves both families |

### 6.5 Categorical preprocessing

```python
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
])
```

| Decision | Choice | Why |
|---|---|---|
| Encoding | One-hot | No true numeric ordering exists across categories; avoids spurious ordinal splits |
| Target encoding | **Excluded** | Only 2–4 categories per column; no cardinality problem, and target encoding adds leakage risk |
| Unknown categories | `handle_unknown='ignore'` | Production may see new categories; the row is still scored (all-zero encoding) instead of crashing |

### 6.6 Class imbalance — SMOTE on the training fold only

```python
full_pipeline = ImbPipeline([
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
])
full_pipeline.fit(X_train_fe, y_train)   # SMOTE only ever sees training data
```

**Why `imblearn.pipeline.Pipeline`:** a plain scikit-learn `Pipeline` cannot contain a resampling step because transformers must preserve row count. `imblearn.Pipeline` supports resampling and — critically — **automatically skips SMOTE during `.transform()` / `.predict()`**, applying it only during `.fit()`. This is the structural guarantee that keeps SMOTE off validation and test data.

**Why SMOTE over alternatives:**

| Alternative | Verdict |
|---|---|
| Random oversampling | Rejected — duplicates exact rows, risking memorization |
| Random undersampling | Rejected — would discard ~368K clean majority rows |
| Class weighting | Kept as a benchmark alternative in M2; SMOTE chosen for uniform cross-model comparability |

**Leakage proof:** after the pipeline, the validation set remains at **~77.5% / 22.5%**, while the training set is balanced **50/50**.

### 6.7 Bug found in the prior notebook (and excluded)

The original `Notebook_2.ipynb` applied IQR-based outlier removal to `SeniorCitizen`, a binary flag. Because ~84% of the population has `SeniorCitizen = 0`, both quartiles equal 0, the IQR collapses to 0, and the acceptable range becomes exactly `[0, 0]` — **every senior citizen would be deleted**. This would silently remove a real, elevated-risk demographic subgroup.

**Resolution:** IQR logic is retained only as a **diagnostic** over genuinely continuous variables (`tenure`, `MonthlyCharges`, `TotalCharges`), and **no rows are ever auto-deleted**.

### 6.8 EDA findings

All statistics were computed on the **training split only** (475,355 rows).

**Data quality**

| Check | Result |
|---|---|
| Missing values | 0 / 21 columns |
| Missing labels | 0 |
| Duplicate rows | 0 |
| `id` uniqueness | Confirmed; dropped as a feature |
| Outliers removed | 0 |

**Strongest churn correlates**

| Rank | Feature | Signal |
|---|---|---|
| 1 | `Contract` | Month-to-month **42.1%** churn vs One-year **5.8%** vs Two-year **0.9%** |
| 2 | `PaymentMethod` | Electronic check **48.9%** churn vs automatic methods ~7–8% |
| 3 | `InternetService` | Fiber optic **41.8%** vs DSL **10.1%** vs No internet **1.4%** |
| 4 | `tenure` | Churners concentrate in the first 12 months; 3–5× the rate of 49+ month customers |
| 5 | `OnlineSecurity` / `TechSupport` | Customers without them churn at 2–3× the rate |
| 6 | `PaperlessBilling` | Yes → **31.9%** vs No → **7.6%** |
| 7 | `SeniorCitizen` | Moderately elevated churn; flagged for subgroup fairness monitoring |
| 8 | `gender` | Near-zero difference (~0.5 pp); no gender signal |

**Top point-biserial correlations with churn**

| Feature | r |
|---|---|
| `PaymentMethod_Electronic check` | +0.477 |
| `Contract_Month-to-month` | +0.471 |
| `InternetService_Fiber optic` | +0.423 |
| `OnlineSecurity_No` | +0.422 |
| `tenure` | −0.419 |
| `TechSupport_No` | +0.412 |
| `tenure_group_0-12` | +0.379 |
| `Contract_Two year` | −0.351 |

**Multicollinearity:** `tenure` and `TotalCharges` are strongly correlated (since `TotalCharges ≈ tenure × MonthlyCharges`). This is a concern for coefficient-based models but not for tree ensembles. Both features are retained.

**Fairness:** gender shows no meaningful disparity. Senior citizens churn at a moderately higher rate and are flagged for **separate recall reporting** in M2, not exclusion.

### 6.9 Persisted M1 artifacts

| Artifact | Contents | Role |
|---|---|---|
| `preprocessing_pipeline.joblib` | Fitted `ColumnTransformer` | Loaded by the API at inference time — eliminates train/serve skew |
| `train_processed.npz` | SMOTE-balanced encoded features + labels | Direct input to M2 training |
| `val_processed.npz` | Encoded validation features + labels (no SMOTE) | Held-out evaluation |
| `kaggle_test_processed.npz` | Encoded Kaggle test features + ids | Final submission scoring |
| `feature_names.json` | Ordered list of 54 column names | Maps importances back to readable names |

---

## 7. Milestone 2 — Model Development & Evaluation

**Key files:** `metrics/metrics.json`, `metrics/m2_eval_insights.json`, `reports/M2_Evaluation_Report.docx`, `experiments/alternate_lineage/m2_lean.py`, `experiments/alternate_lineage/m3_advanced.py`

### 7.1 Training protocol

- **Data:** 40,000-row stratified subsample of the SMOTE-balanced training set (for compute efficiency; validation AUC is within ~0.005 of full-data training).
- **Cross-validation:** 3-fold stratified CV.
- **Evaluation:** untouched 118,839-row validation set at the realistic 22.52% churn rate.
- **Metrics:** ROC-AUC, PR-AUC, F1, accuracy, precision, recall, confusion matrix, training time.

### 7.2 Final candidate comparison (production package)

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | CV ROC-AUC | Train time |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.9126 | 0.7433 | 0.6818 | 0.5587 | 0.8744 | 0.9205 | 62.8 s |
| Gradient Boosting | **0.9127** | **0.7442** | 0.6903 | 0.5864 | 0.8389 | 0.9418 | 168.0 s |
| **XGBoost (production)** | 0.9112 | 0.7430 | **0.6937** | **0.6114** | 0.8017 | **0.9505** | **3.6 s** |
| Stacked Ensemble | 0.9082 | 0.7416 | 0.6937 | 0.6089 | 0.8060 | — | 77.0 s |

**Why XGBoost wins despite a marginally lower validation ROC-AUC than Gradient Boosting:**

1. Best cross-validated ROC-AUC (**0.9505**) and stable folds (std < 0.002).
2. **47× faster training** (3.6 s vs 168 s) and faster inference.
3. Best F1 and precision among the top models.
4. The Gradient Boosting difference (0.0015 AUC) is within CV noise.
5. The stacked ensemble underperforms its base learners because the base models are highly correlated — added complexity without lift.

### 7.3 Threshold optimization

The default 0.5 threshold is wrong for this cost structure. The team swept thresholds and maximized expected business value:

| Metric at optimal threshold (0.060) | Value |
|---|---|
| True positives | 26,071 |
| False positives | 38,432 |
| False negatives | 692 |
| Recall | **97.41%** |
| Precision | **40.42%** |
| Expected net value | **$3,785,740** |

The low threshold is deliberate: catching 97.4% of churners at 40% precision is far more profitable than a conservative 0.5 cutoff that misses thousands of at-risk customers.

### 7.4 Feature importance (XGBoost gain)

| Rank | Feature | Importance |
|---|---|---|
| 1 | `Contract_Month-to-month` | 0.3297 |
| 2 | `PaymentMethod_Electronic check` | 0.1143 |
| 3 | `InternetService_Fiber optic` | 0.1133 |
| 4 | `OnlineSecurity_No` | 0.0435 |
| 5 | `PaperlessBilling_Yes` | 0.0363 |
| 6 | `TechSupport_No` | 0.0252 |
| 7 | `Dependents_Yes` | 0.0241 |
| 8 | `gender_Male` | 0.0179 |
| 9 | `Contract_Two year` | 0.0173 |
| 10 | `StreamingTV_Yes` | 0.0166 |
| 11 | `tenure` | 0.0124 |
| 12 | `StreamingMovies_No` | 0.0122 |
| 13 | `PaperlessBilling_No` | 0.0118 |
| 14 | `StreamingTV_No` | 0.0116 |
| 15 | `Dependents_No` | ~0.011 |

### 7.5 SHAP insights (top 10 by mean |SHAP|)

| Feature | Mean absolute SHAP | Direction |
|---|---|---|
| `tenure` | 0.930 | decreases churn |
| `Contract_Month-to-month` | 0.765 | decreases churn* |
| `PaperlessBilling_Yes` | 0.603 | decreases churn* |
| `PaymentMethod_Electronic check` | 0.553 | decreases churn* |
| `InternetService_Fiber optic` | 0.428 | decreases churn* |
| `Contract_Two year` | 0.408 | decreases churn |
| `Dependents_No` | 0.398 | decreases churn* |
| `PaperlessBilling_No` | 0.341 | increases churn |
| `TotalCharges` | 0.302 | increases churn |
| `Partner_No` | 0.294 | decreases churn* |

\*The `direction` field in `shap_insights.json` is a simplified sign proxy; business interpretation from EDA is the more reliable direction guide (e.g. month-to-month contracts **increase** churn).

### 7.6 Alternate lineage (`experiments/alternate_lineage`)

An earlier/parallel implementation (`m2_lean.py`, `m3_advanced.py`) used **Logistic Regression, XGBoost, and LightGBM** (Random Forest was dropped there due to memory constraints) and produced:

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | ~0.9103 | ~0.7326 |
| XGBoost (tuned) | ~0.9140 | ~0.7491 |
| LightGBM (tuned) | **0.9142** | **0.7494** |
| Weighted Ensemble (LR/XGB/LGB) | **0.9148** | **0.7509** |
| Simple Average Ensemble | ~0.9146 | ~0.7505 |
| Max Ensemble | ~0.9147 | ~0.7507 |
| Mean Ensemble | ~0.9148 | ~0.7509 |

- Threshold optimization there maximized **F2** at **~0.20** (F2 ≈ 0.7944), using **$200 FN / $50 FP**.
- Kaggle submissions were generated for LR, XGBoost, LightGBM, and the weighted ensemble.
- The alternate `experiments/alternate_lineage/docs/Alternate_Final_Report.docx` reports **LightGBM 0.9142** and **weighted ensemble 0.9148** on 254,655 customers.

> The production package (`src/`, `models/`, `data/`, `mlflow/`) is the polished final deliverable and uses the XGBoost + $200/$20 + threshold 0.060 configuration.

---

## 8. Milestone 3 — Advanced Techniques & API Serving

**Key files:** `src/api/main.py`, `src/api/client.py`, `experiments/alternate_lineage/m3_advanced.py`

### 8.1 Advanced techniques explored

| Technique | Result |
|---|---|
| **Weighted average ensemble** | Best ensemble ROC-AUC ~0.9148; weights optimized on validation |
| **Simple average ensemble** | Nearly identical (~0.9146); robust baseline |
| **Max-probability ensemble** | Pessimistic / risk-averse variant |
| **Mean-probability ensemble** | Conservative variant |
| **Permutation importance** | Ranks features by validation ROC-AUC drop when shuffled |
| **SHAP TreeExplainer** | Per-prediction attribution and global summary |
| **Feature selection** | Low-importance features (<0.001 permutation importance) identified as removal candidates |

### 8.2 FastAPI service

The service loads all artifacts at startup:

- `best_model.pkl` — production XGBoost
- `all_models.pkl` — candidate models
- `preprocessing_pipeline.joblib` — fitted transformer
- `feature_names.json`, `threshold_config.json`, `metrics.json`, `shap_insights.json`

It reconstructs the four engineered features from raw customer input before applying the saved pipeline — ensuring the API accepts **customer-friendly raw JSON** while still using the exact training-time transformations.

### 8.3 Risk tiers

| Tier | Probability range | Recommended action |
|---|---|---|
| **CRITICAL** | ≥ 0.70 | Immediate retention call within 24h + targeted offer |
| **HIGH** | 0.40 – 0.70 | Loyalty team outreach within 7 days; contract-extension offer |
| **MEDIUM** | 0.15 – 0.40 | Automated retention email / add-on discount |
| **LOW** | < 0.15 | Standard service; monitor next cycle |

### 8.4 Docker

`docker/Dockerfile` builds a `python:3.12-slim` image with FastAPI, Uvicorn, NumPy, pandas, scikit-learn, XGBoost, and joblib, exposing port 8000. Build it from the repository root with `docker build -f docker/Dockerfile -t churn-api .`.

---

## 9. Milestone 4 — MLOps, Drift Monitoring & Dashboard

**Key files:** `src/monitoring/drift_monitor.py`, `src/pipeline/retrain.py`, `src/dashboard/app.py`, `metrics/m4_drift_report.json`, `mlflow/mlflow.db`

### 9.1 Experiment tracking with MLflow

| Item | Value |
|---|---|
| Tracking backend | SQLite (`mlflow.db`) |
| Experiment | `churn_prediction_v1` |
| Registered model | `churn_xgboost_prod` (version 1, `production` alias) |
| Logged parameters | Model type, hyperparameters, train/val sizes, trigger reason |
| Logged metrics | ROC-AUC, PR-AUC, F1, accuracy, CV mean/std, training time |
| Logged artifacts | Model (`model.ubj`), feature importance, charts, confusion matrix |
| Environment | Python 3.12.13, XGBoost 2.1.3, MLflow 3.14.0 |

### 9.2 Drift detection

`DriftMonitor` compares a **reference distribution** (validation set) against a **current batch** using:

- **PSI (Population Stability Index)** — reference-quantile binning, epsilon smoothing, 10 bins.
- **Kolmogorov–Smirnov two-sample test** — distribution-shape check.

| PSI | Severity | Action |
|---|---|---|
| < 0.10 | none | No action |
| 0.10 – 0.25 | minor | Monitor closely |
| ≥ 0.25 | major | Retrain trigger |

**Retrain decision rule (any one fires):**

1. **≥ 1 feature** with major drift (PSI ≥ 0.25), OR
2. **≥ 5 features** with minor drift (PSI ≥ 0.10), OR
3. **AUC drop ≥ 0.03** on labeled recent data vs the reference.

**Latest simulated production report (`m4_drift_report.json`):**

| Feature | PSI | KS | Severity |
|---|---|---|---|
| `tenure` | 22.822 | 0.514 | major |
| `TotalCharges` | 3.804 | 0.485 | major |
| `MonthlyCharges` | 1.159 | 0.319 | major |
| all other 51 features | 0.000 | 0.000 | none |

**Result:** 3 major drift features → `should_retrain = true`. This simulates a realistic three-month production shift (shorter tenures, higher monthly charges).

### 9.3 Automated retraining

`retrain.py` implements a **champion/challenger** pipeline:

```
Drift report
    │
    ▼
evaluate_retrain_decision()  ── no trigger ──► exit
    │ trigger / --force
    ▼
Load processed data (40k subsample for speed)
    │
    ▼
3-fold CV + train XGBoost
    │
    ▼
Log run + metrics + model to MLflow
    │
    ▼
Back up old best_model.pkl
    │
    ▼
Save new best_model.pkl
    │
    ▼
Promote only if ΔAUC ≥ 0.005 (champion/challenger policy)
```

Supported retrain models: `xgboost` (default), `random_forest`, `gradient_boosting`.

### 9.4 Streamlit dashboard

Five pages, all reading local artifacts (no database required):

1. **📊 KPI Overview** — total customers, actual churn rate, at-risk count, critical count, average monthly charges, monthly/critical revenue at risk, probability distribution, risk-tier breakdown, model metrics, expected business value.
2. **🔍 Segment Drill-down** — churn rate by Contract, tenure group, InternetService, PaymentMethod, OnlineSecurity, TechSupport, PaperlessBilling, Dependents, Partner, SeniorCitizen, StreamingTV; sortable; Contract × PaymentMethod heatmap; tenure vs monthly-charges scatter.
3. **🎯 Feature Importance** — top 20 XGBoost gain features and top 10 SHAP features (red = increases churn, green = decreases), plus an interpretation guide.
4. **⚠️ Drift Monitoring** — PSI/KS table, severity badges, retrain-trigger status, top-10 drifted features chart, retraining strategy.
5. **👤 Customer Scorer** — interactive raw-feature form; scores in-process or via the live API; returns probability, risk tier, top drivers, and a recommended retention action.

### 9.5 HTML monitoring dashboard (alternate lineage)

`experiments/alternate_lineage/m4_mlops.py` also generates a self-contained `churn_dashboard.html` using Chart.js, with KPI cards, model comparison, drift status, risk distribution, degradation-under-drift chart, and an MLOps pipeline diagram.

---

## 10. Milestone 5 — Final Deliverables

| Deliverable | Path |
|---|---|
| M1 EDA Report (Word) | `reports/M1_EDA_Report.docx` |
| M2 Evaluation Report (Word) | `reports/M2_Evaluation_Report.docx` |
| M5 Final Report (Word) | `reports/M5_Final_Report.docx` |
| M5 Final Presentation | `reports/M5_Final_Presentation.pptx` / `.pdf` |
| M1 Jupyter Notebook | `notebooks/01_data_pipeline.ipynb` |
| EDA charts | `figures/m1/` |
| Model evaluation charts | `figures/m2/` |
| Drift charts | `figures/m4/` |
| Alternate final report | `experiments/alternate_lineage/docs/Alternate_Final_Report.docx` |
| Demo walkthrough | `docs/DEMO_GUIDE.md` |

### M5 report highlights

- Complete system architecture across data, model, serving, monitoring, and presentation layers.
- Final model: XGBoost, 736,602 training rows, 54 features, validation ROC-AUC 0.9112, PR-AUC 0.7430, CV ROC-AUC 0.9505.
- API latency: **5–12 ms** single prediction; batch throughput **~19,000 predictions/second** (1,000 customers in ~52 ms).
- Drift evaluation flags 3 major-drift features and correctly triggers retraining.
- Business impact: **~$3.79M** expected net value on the 118,839-customer validation cohort; extrapolated to ~**$31.8M annually** for a 1M-customer base at quarterly scoring.

---

## 11. Final Model Card

| Field | Value |
|---|---|
| **Model name** | Customer Churn XGBoost |
| **Version** | `xgboost-v1.0.0` |
| **Type** | `XGBClassifier` (gradient-boosted trees) |
| **Task** | Binary classification (churn / no churn) |
| **Input** | 19 raw Telco features → 54 engineered features |
| **Output** | Churn probability, binary label, risk tier, top 3 drivers |
| **Training data** | 736,602 SMOTE-balanced rows (40k subsample used for final fit) |
| **Validation data** | 118,839 rows, 22.52% churn |
| **ROC-AUC** | 0.9112 |
| **PR-AUC** | 0.7430 |
| **F1** | 0.6937 |
| **Accuracy** | 0.8406 |
| **Precision** | 0.6114 |
| **Recall** | 0.8017 |
| **CV ROC-AUC** | 0.9505 (std < 0.002) |
| **Decision threshold** | 0.060 |
| **Recall @ threshold** | 97.41% |
| **Precision @ threshold** | 40.42% |
| **Expected net value** | $3,785,740 (validation cohort) |
| **Training time** | 3.6 s |
| **Model size** | ~0.65 MB (`best_model.pkl` / `model.ubj`) |
| **Framework** | XGBoost 2.1.3, scikit-learn 1.5.2 |
| **Registry** | MLflow `churn_xgboost_prod` v1 (`production`) |

### Intended use

- Score telecom customers for churn risk.
- Prioritize retention outreach by risk tier.
- Support what-if analysis and segment-level retention planning.

### Out-of-scope use

- Credit, employment, housing, or other high-stakes eligibility decisions.
- Customers outside the Telco-like schema without retraining.
- Real-time behavioral/streaming signals (not in the current feature set).

### Ethical / fairness notes

- Gender shows near-zero churn disparity.
- Senior citizens churn at a moderately higher rate; subgroup recall should be monitored.
- The model should not be used to deny service; it is a prioritization tool for retention offers.
- Probability outputs are calibrated to a 50% SMOTE base rate, not the real 22.5% base rate — use thresholding for decisions and recalibrate if true probabilities are needed.

---

## 12. Artifacts & Configuration Reference

### 12.1 Model and data artifacts (`models/`, `data/`, `mlflow/`)

| File | Size | Purpose |
|---|---|---|
| `best_model.pkl` | ~0.65 MB | Production XGBoost model |
| `all_models.pkl` | ~18 MB | All candidate models bundled |
| `ensemble_model.pkl` | ~3.9 MB | Weighted ensemble (LR + XGB + LGB) |
| `model.ubj` | ~0.65 MB | XGBoost UBJ format (MLflow artifact) |
| `MLmodel` | small | MLflow model metadata |
| `conda.yaml` | small | MLflow conda environment |
| `python_env.yaml` | small | MLflow virtualenv spec |
| `preprocessing_pipeline.joblib` | ~10 KB | Fitted `ColumnTransformer` |
| `feature_names.json` | small | 54 ordered feature names |
| `train_processed.npz` | ~30 MB | SMOTE-balanced training set |
| `val_processed.npz` | ~4.7 MB | Validation set |
| `kaggle_test_processed.npz` | ~10.5 MB | Encoded Kaggle test set |
| `mlflow.db` | ~1.5 MB | MLflow SQLite tracking store |

### 12.2 Configuration files (`metrics/`)

| File | Key contents |
|---|---|
| `metrics.json` | Full metrics for RF, GB, XGB, stacked ensemble |
| `threshold_config.json` | `best_model: xgboost`, `optimal_threshold: 0.06`, business assumptions, threshold-curve summary |
| `feature_importance.json` | XGBoost top-20 gain importance |
| `shap_insights.json` | Top-10 SHAP features + expected value |
| `m1_eda_insights.json` | Dataset stats, feature breakdown, correlations, churn-by-segment, bias warnings |
| `m2_eval_insights.json` | Model results, key findings, top features |
| `m4_drift_report.json` | Per-feature PSI/KS, severity, retrain decision |
| `threshold_config.json` business block | `intervention_cost_per_customer: 20.0`, `saved_churner_value: 200.0` |

### 12.3 Key constants in code

| Constant | Value | Where |
|---|---|---|
| `MODEL_VERSION` | `"xgboost-v1.0.0"` | `src/api/main.py` |
| `THRESHOLD` | `0.06` (from config) | `src/api/main.py` |
| `DEFAULT_THRESHOLD` | `0.5` | `src/api/main.py` |
| Risk tiers | 0.70 / 0.40 / 0.15 | `src/api/main.py` |
| PSI warn / alert | 0.10 / 0.25 | `src/monitoring/drift_monitor.py` |
| Min minor-drift features | 5 | `src/monitoring/drift_monitor.py` |
| AUC drop alert | 0.03 | `src/monitoring/drift_monitor.py` |
| Promotion ΔAUC | 0.005 | `src/dashboard/app.py` / MLOps docs |
| Random seed | 42 | everywhere |

---

## 13. How to Run the Project

### 13.1 Prerequisites

```bash
python 3.12
pip install -r requirements.txt
```

> **Python 3.12 is required.** The model artifacts were serialized with
> scikit-learn 1.5.2, XGBoost 2.1.3, NumPy 2.1.3, and pandas 2.2.3; those
> versions are pinned in `requirements.txt` and `docker/requirements-api.txt`.
> Loading them with a newer scikit-learn can fail (for example, the `_loss`
> module was reorganized in later releases).

All commands below assume you are in the repository root (`DEPI_Project/`). The Python modules resolve their data, model, and metric paths relative to the project root, so there is no need to `cd` into a package folder.

Core dependencies: NumPy, pandas, SciPy, scikit-learn, joblib, XGBoost, LightGBM, imbalanced-learn, SHAP, MLflow, FastAPI, Uvicorn, Pydantic, Streamlit, matplotlib, seaborn, Jupyter.

### 13.2 Start the FastAPI scoring service

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open:

- Swagger UI: <http://localhost:8000/docs>
- Health: <http://localhost:8000/health>
- Metadata: <http://localhost:8000/metadata>

### 13.3 Start the Streamlit dashboard

```bash
streamlit run src/dashboard/app.py --server.port 8501
```

Open <http://localhost:8501>.

### 13.4 Open the MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5000
```

Open <http://localhost:5000>. Inspect the `churn_prediction_v1` experiment and the `churn_xgboost_prod` registered model.

### 13.5 Run drift detection

```bash
python -m src.monitoring.drift_monitor
```

This runs the smoke test: loads the validation reference, simulates drifted data, and prints the drift summary and retrain decision.

### 13.6 Trigger automated retraining

```bash
python -m src.pipeline.retrain --drift-report metrics/m4_drift_report.json
# or force a retrain regardless of drift:
python -m src.pipeline.retrain --force
# choose a different model family:
python -m src.pipeline.retrain --force --model random_forest
```

The retrained model is written to `models/best_model.pkl`; MLflow runs are logged to `mlflow/mlflow.db`.

### 13.7 Use the Python client

```python
from src.api.client import ChurnClient

c = ChurnClient("http://localhost:8000")
print(c.health())
print(c.metadata())

customer = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 180.0,
}
print(c.predict(customer, customer_id="CUST-001"))
```

### 13.8 Build and run the Docker image

```bash
docker build -f docker/Dockerfile -t churn-api .
docker run -p 8000:8000 churn-api
```

### 13.9 Run the alternate M2/M3/M4 scripts

The alternate scripts resolve paths relative to the project root and write to `experiments/alternate_lineage/outputs/`.

```bash
python experiments/alternate_lineage/m2_lean.py       # LR, XGBoost, LightGBM; models, thresholds, charts, submission
python experiments/alternate_lineage/m3_advanced.py   # ensembles, permutation importance, model card, docs
python experiments/alternate_lineage/m4_mlops.py      # drift analysis, degradation scenarios, HTML dashboard, docs
```

### 13.10 Reproduce Milestone 1

Open and run:

```
notebooks/01_data_pipeline.ipynb
```

The notebook resolves the project root automatically and writes the processed `.npz` files and `feature_names.json` to `data/processed/`, the fitted pipeline to `data/artifacts/`, and charts to `figures/notebooks/`.

---

## 14. API Reference

Base URL: `http://localhost:8000`

### 14.1 `GET /health`

Liveness check.

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "xgboost-v1.0.0",
  "time": 1750000000.0
}
```

### 14.2 `GET /metadata`

Model info, feature schema, threshold, validation metrics, SHAP top features, business assumptions.

### 14.3 `POST /predict`

Score a single raw customer record.

**Request body** (19 fields):

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "No",
  "Dependents": "No",
  "tenure": 2,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 95.5,
  "TotalCharges": 180.0
}
```

**Response:**

```json
{
  "churn_probability": 0.9082,
  "churn_label": 1,
  "threshold_used": 0.06,
  "risk_tier": "CRITICAL",
  "customer_id": null,
  "top_drivers": [
    {
      "feature": "Contract_Month-to-month",
      "value": 1.0,
      "contribution_score": 0.3297,
      "direction": "increases churn"
    }
  ],
  "model_version": "xgboost-v1.0.0",
  "latency_ms": 11.5
}
```

### 14.4 `POST /predict/batch`

Score many customers in one call.

```json
{
  "customers": [ { ...customer 1... }, { ...customer 2... } ],
  "threshold": 0.06
}
```

**Response:**

```json
{
  "predictions": [
    {
      "churn_probability": 0.91,
      "churn_label": 1,
      "threshold_used": 0.06,
      "risk_tier": "CRITICAL",
      "customer_id": "0",
      "model_version": "xgboost-v1.0.0",
      "latency_ms": 0.0
    }
  ],
  "summary": {
    "n": 2,
    "n_churn_predicted": 1,
    "avg_probability": 0.62,
    "max_probability": 0.91,
    "total_latency_ms": 12.0,
    "throughput_per_sec": 166.7
  }
}
```

### 14.5 `POST /predict/raw`

Score an already-processed 54-dimensional vector (skips the preprocessing pipeline).

```json
{
  "features": [0.0, 0.0, 0.0, "... 54 values total ..."],
  "threshold": 0.06
}
```

### 14.6 `GET /`

Service root with endpoint listing and links to `/docs`.

### 14.7 cURL example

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

---

## 15. Dashboard Guide

### Page 1 — KPI Overview

- Total validation customers, actual churn rate, at-risk count (≥ threshold), critical count (≥ 0.7).
- Average monthly charges, monthly revenue at risk, critical revenue at risk.
- Predicted churn probability histogram with threshold/tier lines.
- Risk-tier bar chart (LOW / MEDIUM / HIGH / CRITICAL).
- Model metrics (ROC-AUC, PR-AUC, F1, precision, recall).
- Expected net value and intervention economics.

### Page 2 — Segment Drill-down

- Segment selector: Contract, tenure_group, InternetService, PaymentMethod, OnlineSecurity, TechSupport, PaperlessBilling, Dependents, Partner, SeniorCitizen, StreamingTV.
- Churn-rate bar chart with counts.
- Contract × PaymentMethod heatmap.
- Tenure vs MonthlyCharges scatter colored by churn.

### Page 3 — Feature Importance

- Top 20 XGBoost gain features.
- Top 10 SHAP mean |value| features, colored by direction.
- Business interpretation table.

### Page 4 — Drift Monitoring

- Features checked, major/minor drift counts, retrain triggers.
- Retrain recommendation banner.
- Top-10 drifted features table and PSI bar chart.
- Retraining strategy (trigger conditions, champion/challenger, rollback).

### Page 5 — Customer Scorer

- Form for all 19 raw features.
- Optional live API mode (`http://localhost:8000`).
- In-process fallback using `best_model.pkl` + `preprocessing_pipeline.joblib`.
- Colored result card with probability, tier, threshold, label.
- Top feature drivers table.
- Recommended retention action by tier.

---

## 16. Key Findings & Business Impact

### What drives churn

1. **Contract type is the dominant categorical driver.** Month-to-month customers churn at **~42%**, versus **~5.8%** for one-year and **~0.9%** for two-year contracts — an ~8× spread.
2. **Tenure is the strongest continuous signal.** The first 12 months carry 3–5× the churn risk of 49+ month customers. The engineered `is_new_customer` and `tenure_group` features capture this.
3. **Fiber optic customers churn at ~2× DSL.** This points to a pricing or service-quality issue in the premium tier.
4. **Electronic check payers churn at ~49%**, far above automatic payment methods (~7–8%). This likely proxies lower account stickiness.
5. **Missing OnlineSecurity or TechSupport doubles/triples churn risk.** These add-ons are strong retention levers.
6. **Senior citizens churn at a moderately higher rate.** Flagged for subgroup fairness monitoring.
7. **Gender has no meaningful predictive signal** (~0.5 pp difference).

### Business recommendations

| Lever | Recommendation |
|---|---|
| Contract | Incentivize longer contracts with loyalty pricing |
| Onboarding | Build a first-12-month onboarding and check-in program |
| Fiber | Investigate fiber pricing/service quality and competitive alternatives |
| Payments | Push auto-pay adoption with a small discount |
| Add-ons | Bundle OnlineSecurity / TechSupport as retention offers |
| Operations | Route CRITICAL customers to immediate human outreach; automate MEDIUM |

### Financial impact

| Scenario | Value |
|---|---|
| Validation cohort (118,839 customers) | **$3,785,740** expected net value at threshold 0.060 |
| Churner capture rate | **97.4%** (only ~2.6% missed) |
| Extrapolated 1M-customer base, quarterly scoring | **~$31.8M/year** |
| Comparison | Rules-based systems typically detect only 30–40% of churners |

---

## 17. Limitations & Known Issues

### Modeling limitations

- **SMOTE-calibrated probabilities.** Training is 50/50 balanced, so raw probabilities are not calibrated to the real 22.5% base rate. Decisions rely on threshold tuning; true probabilities would need Platt/isotonic calibration.
- **40k-row training subsample.** The final fit used a stratified subsample for compute reasons; full-data training may improve performance slightly.
- **No temporal features.** The dataset is a snapshot; seasonality and time-to-churn are not modeled.
- **No interaction-level signals.** Support calls, app logins, and billing-page views are not in the feature set.
- **Snapshot-only Kaggle test.** The test set is unlabeled, so final leaderboard performance is not verified here.

### Operational caveats

- **Project-relative paths.** All scripts resolve their data, model, and metric paths from the repository root. Run commands from `DEPI_Project/` (or put the project root on `PYTHONPATH` when importing modules).
- **Artifact inconsistency.** `m2_eval_insights.json` records `best_model: gradient_boosting` and `optimal_threshold: 0.08`, while the authoritative `threshold_config.json` and `M2_Evaluation_Report.docx` specify **XGBoost at 0.060**. Treat `threshold_config.json` + the M2 report as canonical; the insights JSON contains a stale summary.
- **SHAP direction field.** The simplified `direction` string in `shap_insights.json` is a sign proxy and can contradict EDA intuition (e.g. month-to-month contracts are labeled "decreases churn"). Use the EDA/model report for business direction.
- **Two model lineages.** `experiments/alternate_lineage` (LightGBM / weighted ensemble, threshold ~0.20, $200/$50 costs) and the production package (`src/`, `models/`; XGBoost, threshold 0.060, $200/$20 costs) are different experiments. Do not mix their metrics or artifacts.
- **Synthetic drift demo.** The drift report is generated from a **simulated** production shift, not live traffic.
- **No automated tests.** There is no unit/integration test suite; validation is via notebooks, demo scripts, and manual API checks.

### Data limitations

- The Telco benchmark population may not represent every real customer base.
- No geographic, interaction, or temporal coverage.
- `TotalCharges` can contain empty strings in raw data; the API and pipeline coerce them to `0.0`.

---

## 18. Future Roadmap

| Priority | Enhancement | Effort |
|---|---|---|
| High | **Probability calibration** (isotonic / Platt) on a held-out set | Hours |
| High | **Full-data retraining** (736k rows) instead of the 40k subsample | Hours |
| High | **Automated tests** for API, pipeline, and drift monitor | Days |
| Medium | **A/B testing / champion-challenger** routing in production | 1–2 weeks |
| Medium | **Per-segment threshold calibration** for senior citizens and high-value customers | 1 week |
| Medium | **Cross-region / cross-product validation** and region-specific models | 2–3 weeks |
| Medium | **Real-time streaming features** (support calls, app logins, billing views) via Event Hubs + Feature Store | 4–6 weeks |
| Low | **Multi-model orchestration** (separate models for new, high-value, and support-heavy customers) | 3–4 weeks |
| Low | **ONNX export** for faster cross-platform inference | Days |
| Low | **CI/CD** for model deployment (GitHub Actions + Azure ML) | 1–2 weeks |

---

## Appendix A — Raw Data Dictionary

| Column | Type | Description |
|---|---|---|
| `id` | string/int | Unique customer identifier (join key only; not a feature) |
| `gender` | categorical | `Female`, `Male` |
| `SeniorCitizen` | binary | `0` or `1` |
| `Partner` | categorical | `Yes`, `No` |
| `Dependents` | categorical | `Yes`, `No` |
| `tenure` | numeric | Months with the company (1–72) |
| `PhoneService` | categorical | `Yes`, `No` |
| `MultipleLines` | categorical | `Yes`, `No`, `No phone service` |
| `InternetService` | categorical | `DSL`, `Fiber optic`, `No` |
| `OnlineSecurity` | categorical | `Yes`, `No`, `No internet service` |
| `OnlineBackup` | categorical | `Yes`, `No`, `No internet service` |
| `DeviceProtection` | categorical | `Yes`, `No`, `No internet service` |
| `TechSupport` | categorical | `Yes`, `No`, `No internet service` |
| `StreamingTV` | categorical | `Yes`, `No`, `No internet service` |
| `StreamingMovies` | categorical | `Yes`, `No`, `No internet service` |
| `Contract` | categorical | `Month-to-month`, `One year`, `Two year` |
| `PaperlessBilling` | categorical | `Yes`, `No` |
| `PaymentMethod` | categorical | `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)` |
| `MonthlyCharges` | numeric | Current monthly bill ($18.25–$118.75) |
| `TotalCharges` | numeric/string | Cumulative charges ($18.80–$8,684.80); may contain empty strings in raw data |
| `Churn` | binary | Target: `Yes` / `No` (training only) |

---

## Appendix B — Full 54-Feature Schema

The final feature vector is ordered as follows (from `feature_names.json`):

```
num__tenure
num__MonthlyCharges
num__TotalCharges
num__num_services
num__charges_diff
num__is_new_customer

cat__gender_Female
cat__gender_Male
cat__SeniorCitizen_0
cat__SeniorCitizen_1
cat__Partner_No
cat__Partner_Yes
cat__Dependents_No
cat__Dependents_Yes
cat__PhoneService_No
cat__PhoneService_Yes
cat__MultipleLines_No
cat__MultipleLines_No phone service
cat__MultipleLines_Yes
cat__InternetService_DSL
cat__InternetService_Fiber optic
cat__InternetService_No
cat__OnlineSecurity_No
cat__OnlineSecurity_No internet service
cat__OnlineSecurity_Yes
cat__OnlineBackup_No
cat__OnlineBackup_No internet service
cat__OnlineBackup_Yes
cat__DeviceProtection_No
cat__DeviceProtection_No internet service
cat__DeviceProtection_Yes
cat__TechSupport_No
cat__TechSupport_No internet service
cat__TechSupport_Yes
cat__StreamingTV_No
cat__StreamingTV_No internet service
cat__StreamingTV_Yes
cat__StreamingMovies_No
cat__StreamingMovies_No internet service
cat__StreamingMovies_Yes
cat__Contract_Month-to-month
cat__Contract_One year
cat__Contract_Two year
cat__PaperlessBilling_No
cat__PaperlessBilling_Yes
cat__PaymentMethod_Bank transfer (automatic)
cat__PaymentMethod_Credit card (automatic)
cat__PaymentMethod_Electronic check
cat__PaymentMethod_Mailed check
cat__tenure_group_0-12
cat__tenure_group_13-24
cat__tenure_group_25-48
cat__tenure_group_49-60
cat__tenure_group_61-72
```

**Breakdown:** 6 numeric + 48 one-hot = 54 features.

---

## Appendix C — Glossary

| Term | Meaning |
|---|---|
| **Churn** | A customer cancelling or leaving the service |
| **SMOTE** | Synthetic Minority Over-sampling Technique — generates synthetic minority-class examples by interpolating between nearest minority neighbors |
| **PSI** | Population Stability Index — measures how much a feature's distribution shifted between reference and current data |
| **KS test** | Kolmogorov–Smirnov two-sample test — compares two distributions |
| **ROC-AUC** | Area under the receiver operating characteristic curve; threshold-independent ranking quality |
| **PR-AUC** | Area under the precision-recall curve; more informative under class imbalance |
| **F1 / F2** | Harmonic means of precision and recall; F2 weights recall more heavily |
| **SHAP** | SHapley Additive exPlanations — per-prediction feature attribution |
| **Champion/challenger** | Deployment pattern where a candidate model is compared against the current production model before promotion |
| **Train/serve skew** | Mismatch between training-time and inference-time preprocessing; eliminated here by persisting the fitted pipeline |
| **Data drift** | Change in input feature distributions over time |
| **Concept drift** | Change in the relationship between features and the target over time |
| **ColumnTransformer** | scikit-learn utility that applies different preprocessing to different column groups |
| **Calibration** | Adjusting predicted probabilities to match observed frequencies |

---

## Credits

**Project:** DEPI Machine Learning Capstone — Customer Churn Prediction & Automated Retraining System
**Team:** Customer Churn MLOps Team
**Version:** 1.0
**Stack:** Python · scikit-learn · XGBoost · LightGBM · imbalanced-learn · SHAP · MLflow · FastAPI · Streamlit · Docker · matplotlib · seaborn

---

*This README consolidates the notebooks, reports, artifacts, and code in `data/`, `src/`, `experiments/alternate_lineage/`, `models/`, `mlflow/`, `metrics/`, `figures/`, and `reports/`. Where the two project lineages differ, the production package and its `metrics/threshold_config.json` / `reports/M2_Evaluation_Report.docx` are treated as the final, authoritative source.*
