# Preprocessing Pipeline Documentation
## Customer Churn Prediction System — Milestone 1

This document specifies the preprocessing pipeline's design, the reasoning behind every choice, the alternatives considered and excluded, and — most importantly — the exact mechanism by which the pipeline prevents data leakage. It is meant to be read alongside `Milestone1_Churn_Data_Pipeline.ipynb`, which contains the executed, verifiable implementation of everything described here.

---

## 1. Guiding Principle

> Any computation that *learns* a statistic from data — a mean, a standard deviation, a set of categories, a set of synthetic minority-class neighbors — is only ever permitted to learn it from the **training split**.

This is not a stylistic preference; it is the difference between a pipeline whose validation score is trustworthy and one whose validation score is an optimistic fiction. Every design decision below is a specific instance of this rule.

---

## 2. Pipeline Order and Why Order Matters

```
Raw data (train.csv, test.csv)
        │
        ▼
Train / Validation split  (stratified, 80/20, random_state=42)   ← FIRST, before anything is fit
        │
        ├──► X_train, y_train ──► EDA (informs feature engineering) ──► Feature engineering (stateless)
        │                                                                       │
        │                                                                       ▼
        │                                                   ColumnTransformer.fit_transform()
        │                                                   (median imputer + StandardScaler on numeric;
        │                                                    most-frequent imputer + OneHotEncoder on categorical)
        │                                                                       │
        │                                                                       ▼
        │                                                        SMOTE.fit_resample()  (train only)
        │                                                                       │
        │                                                                       ▼
        │                                                        X_train_processed (balanced, model-ready)
        │
        └──► X_val, y_val ──► Feature engineering (same function, no refitting)
                                            │
                                            ▼
                             ColumnTransformer.transform()   ← reuses train-fitted statistics, NOT refit
                                            │
                                            ▼
                             X_val_processed (real-world 22.5% churn rate, untouched by SMOTE)
```

**Why the split happens before EDA and before any fitting, specifically:** leakage is not only a resampling problem. Computing a scaling mean/std on the full dataset, fitting an encoder's category set on the full dataset, or even choosing which features to engineer by observing patterns across the *entire* dataset are all forms of the validation set quietly influencing a decision it shouldn't have access to yet. Splitting first — and then treating the validation set as untouchable for any `.fit()` call for the rest of the notebook — is what makes every later step provably leakage-free rather than leakage-free "by convention."

---

## 3. Step-by-Step Design Decisions

### 3.1 Train/Validation Split

| Decision | Value | Why |
|---|---|---|
| Split ratio | 80/20 | ~594K total rows means a 20% validation fold is still ~119K rows — far more than needed for a stable ROC-AUC/PR-AUC estimate. No need to sacrifice more training data for stability the way a small dataset would require. |
| Stratification | On `Churn` | The target is imbalanced (3.4:1, see EDA Report §2). A plain random split has non-trivial variance in resulting class ratio, especially in the smaller fold. Stratifying forces both splits to preserve the population churn rate exactly, keeping validation metrics comparable across future experiments. |
| `random_state` | 42, fixed | Reproducibility — every teammate and every re-run gets an identical split. |

**Alternative considered and excluded — k-fold cross-validation only, no fixed holdout:** k-fold CV is still used, but *within* the training fold, for Milestone 2's hyperparameter tuning. A single untouched holdout is additionally reserved here because repeatedly evaluating against the same data during iterative model development (even via CV) can lead to subtle overfitting to that data over many iterations. A holdout that's touched only once, at the end, is the cleanest final judge.

### 3.2 Feature Engineering (Stateless)

Four features were engineered — `num_services`, `charges_diff`, `tenure_group`, `is_new_customer` — each derived from a row's own values only (no cross-row statistics). Full rationale for each, and the alternative that was deliberately excluded (a `MonthlyCharges / TotalCharges` ratio feature, rejected for near-collinearity with `1/tenure` and numerical instability at low tenure), is documented in the notebook, §7, and summarized in the EDA Report §8.

**Why statelessness matters for leakage specifically:** because these transformations don't fit anything, it is safe to apply the same function independently to train, validation, and the Kaggle test set without needing to "reuse" any learned parameter — unlike every step from here on.

### 3.3 Numeric Preprocessing: Median Imputation + Standard Scaling

```python
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
])
```

| Decision | Choice | Alternative(s) excluded | Why |
|---|---|---|---|
| Imputation strategy | Median | Mean; constant-fill | Median is robust to skew/outliers (e.g., `TotalCharges`'s long right tail). A single very-high-value customer shouldn't be able to pull the imputed value for everyone else. Currently inert (0 missing values today, EDA Report §1) but included defensively for production data drift. |
| Scaling | `StandardScaler` (z-score) | `MinMaxScaler` | Milestone 2 keeps Logistic Regression as an interpretable baseline alongside tree ensembles. Standardization keeps coefficients on a comparable scale and is less distorted by a few extreme values than min-max scaling, where a single high outlier defines the max and compresses everything else. Tree-based models (the primary Milestone 2 candidates) are scale-invariant and don't need this — but it doesn't hurt them, so one shared pipeline serves both model families without duplicating logic. |

### 3.4 Categorical Preprocessing: Most-Frequent Imputation + One-Hot Encoding

```python
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
])
```

| Decision | Choice | Alternative(s) excluded | Why |
|---|---|---|---|
| Encoding | One-hot | Ordinal/label encoding | None of these categoricals have a numeric ordering that's true across the board — encoding `PaymentMethod` as 0/1/2/3 would falsely imply a meaningful numeric progression between payment types, which tree models could exploit as spurious ordinal splits and linear models would misinterpret entirely. One-hot avoids inventing an ordering that doesn't exist, at the cost of more columns (54 post-encoding — a non-issue at this cardinality). |
| Encoding | One-hot | Target encoding | Target encoding (replacing a category with its mean churn rate) is popular for **high-cardinality** columns. Every categorical here has only 2–4 values — one-hot doesn't create a dimensionality problem at this scale. Target encoding was excluded specifically because it solves a cardinality problem this dataset doesn't have, while introducing a genuine leakage risk of its own (target encoding requires careful out-of-fold computation to avoid literally encoding the answer into the feature). We didn't need that risk. |
| Unknown categories | `handle_unknown='ignore'` | Default (raise error) | Production data will eventually contain a category value unseen in training (a new `PaymentMethod` the business introduces, a data-entry typo). Without this flag, the encoder crashes the entire scoring pipeline on that one row. With it, the row is still scored (encoded as all-zeros for that feature) — a deliberate robustness trade-off: some information loss for that single row, in exchange for the pipeline staying alive in production. |

### 3.5 Class Imbalance Handling: SMOTE, Applied Only to the Training Fold

```python
full_pipeline = ImbPipeline([
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
])
full_pipeline.fit(X_train_fe, y_train)   # SMOTE only ever sees training data
```

**Why `imblearn.pipeline.Pipeline` and not `sklearn.pipeline.Pipeline`:** a plain sklearn `Pipeline` cannot contain a resampling step, because standard sklearn transformers are contractually required to return the same number of rows they received — SMOTE changes row count. `imblearn.Pipeline` is a drop-in replacement that supports resampling steps and — critically — **automatically skips the resampling step at `.transform()`/`.predict()` time**, applying it only during `.fit()`. This single library-level behavior is the actual mechanism (not just a convention) that keeps SMOTE off validation and test data.

**Why SMOTE over random oversampling:** SMOTE generates *synthetic* minority examples by interpolating between existing minority points and their nearest minority neighbors, rather than duplicating existing rows verbatim. Naive duplication risks the model memorizing exact repeated examples; interpolation produces more varied synthetic points.

**Why SMOTE over random undersampling:** undersampling the majority class would discard ~370K real, clean majority-class rows (EDA Report §1 confirms no data-quality issues that would make discarding them appealing) — throwing away information for no benefit when we have enough compute and memory to keep it.

**Why SMOTE was chosen as primary over class-weighting (`class_weight='balanced'` / `scale_pos_weight`), and why we don't dismiss the alternative:**
1. SMOTE benefits every model type uniformly, including any that lack a native `class_weight` parameter — keeping Milestone 2's cross-model comparison apples-to-apples.
2. At only 3.4:1 imbalance with ~106K real training-fold minority examples (EDA Report §2), SMOTE has ample minority-class density to interpolate from safely — its main failure mode (synthesizing unrealistic points from a too-sparse minority class) is not a serious risk here.
3. We are **not** asserting SMOTE is unconditionally superior — the honest position is "it's model-dependent." Milestone 2's evaluation is expected to benchmark SMOTE-balanced training against class-weighted training empirically, using this same validation fold as the tiebreaker.

**The leakage proof, stated precisely:** if `SMOTE().fit_resample(X, y)` were run on the *full* dataset before any split, some synthetic training points could be interpolated using neighbors that later end up in the validation fold — meaning validation rows would have directly shaped what the model trained on. The resulting validation accuracy would then be measuring something closer to memorization than generalization. Because SMOTE is a pipeline step fit exclusively on `X_train_fe`/`y_train`, and because `imblearn.Pipeline` structurally cannot apply it during `.transform()`, this scenario is prevented by construction, not by discipline alone. The notebook includes a numerical verification of this (§8.4): the post-pipeline validation set's class balance remains ~77.5%/22.5% — its true real-world distribution — while the training set is rebalanced to 50/50.

---

## 4. Bug Found in the Prior Working Notebook, and Why It Was Excluded Rather Than Patched

The original `Notebook_2.ipynb` applied IQR-based outlier removal to `SeniorCitizen`, a binary flag. Because roughly 84% of the population has `SeniorCitizen = 0`, both the 25th and 75th percentiles equal 0, so the interquartile range collapses to 0 and the "acceptable" range becomes exactly `[0, 0]`. Every senior citizen would register as a statistical outlier under this rule. This is not a cosmetic bug — it would silently delete a real, moderately elevated-risk demographic subgroup (EDA Report §4, §7) from the training data, degrading both model quality and fairness.

**Resolution:** IQR-based outlier logic is retained in the pipeline **only** as a diagnostic report over genuinely continuous variables (`tenure`, `MonthlyCharges`, `TotalCharges`), and is never used to automatically delete rows for any variable, continuous or otherwise. See EDA Report §6 for the full outlier findings.

---

## 5. Persisted Artifacts and Their Production Role

| Artifact | Contents | Role in later milestones |
|---|---|---|
| `preprocessing_pipeline.joblib` | The fitted `ColumnTransformer` (imputers, scaler, encoder) | Milestone 3's deployed REST API loads this exact object and calls `.transform()` on every incoming scoring request, guaranteeing production preprocessing is bit-for-bit identical to training preprocessing. This is the single most common source of training/serving skew in real ML systems, and this artifact is what eliminates it. |
| `train_processed.npz` | SMOTE-balanced, fully encoded training features + labels | Milestone 2 loads directly — no need to repeat any preprocessing. |
| `val_processed.npz` | Encoded validation features + labels, **untouched by SMOTE**, real-world class balance | Milestone 2's held-out evaluation set. |
| `kaggle_test_processed.npz` | Encoded Kaggle competition scoring batch + row `id`s | Ready for a Milestone-2 trained model to produce the final Kaggle submission. |
| `feature_names.json` | Ordered list of the 54 post-encoding column names | Maps model feature-importances back to human-readable names in Milestone 2's reporting. |

---

## 6. What This Pipeline Deliberately Does Not Do (and Why)

- **No hyperparameter tuning or model selection** — that is explicitly Milestone 2's responsibility. A single Logistic Regression "sanity check" model is fit here only to confirm the pipeline produces a learnable, non-suspicious signal (ROC-AUC ≈ 0.91 on untouched validation) — not to select a production model.
- **No decision-threshold tuning** — the sanity-check model uses the default 0.5 threshold. Milestone 2 owns formally tuning this against real business costs (cost of a missed churner vs. cost of an unnecessary retention offer).
- **No row deletion** — not for missing values (none existed), not for duplicates (none existed), and not for outliers (none were judged to be data errors rather than genuine customers; see §4 for the case where a prior approach would have deleted rows incorrectly).
