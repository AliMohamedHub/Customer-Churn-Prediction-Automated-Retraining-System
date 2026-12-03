# Alternate lineage — LightGBM / weighted ensemble

This folder preserves the earlier M2–M4 experiment lineage used before the
final production package was assembled. It is **not** the production system.

## What is here

| File | Purpose |
|---|---|
| `m2_lean.py` | Trains Logistic Regression, XGBoost, and LightGBM; saves the best model, metrics, threshold analysis, charts, and a Kaggle submission. |
| `m3_advanced.py` | Builds voting/stacking/weighted ensembles, permutation importance, model card, and documentation. Requires `m2_lean.py` output. |
| `m4_mlops.py` | Drift analysis, degradation scenarios, HTML dashboard, and MLOps documentation. Requires `m2_lean.py` output. |
| `docs/Alternate_Final_Report.docx` | Final report from this lineage. |
| `docs/EDA_Report.md` | EDA notes for the alternate pipeline. |
| `docs/Preprocessing_Pipeline_Documentation.md` | Preprocessing documentation. |
| `outputs/` | Generated at runtime (not committed). |

## How to run

From the repository root:

```bash
python experiments/alternate_lineage/m2_lean.py
python experiments/alternate_lineage/m3_advanced.py
python experiments/alternate_lineage/m4_mlops.py
```

The scripts read the shared model-ready data from `data/processed/` and write
all results to `experiments/alternate_lineage/outputs/`.

## Relationship to the final package

- This lineage uses a different cost assumption (**$200 per missed churner,
  $50 per false alarm**) and optimizes **F2** at a threshold of about **0.20**.
- The production package (`src/`, `models/`) uses **XGBoost**, a **$200/$20**
  cost model, and a threshold of **0.060**.
- Do not mix metrics or artifacts between the two lineages.
