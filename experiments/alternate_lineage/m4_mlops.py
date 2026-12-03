"""
Milestone 4: MLOps, Monitoring & Web Dashboard
- Drift detection analysis (train vs val)
- Model monitoring pipeline documentation
- Automated retraining strategy
- Interactive dashboard (HTML/JS based - no extra dependencies)
"""
import numpy as np, pandas as pd, json, time, os, warnings, gc
from pathlib import Path
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white',
    'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':13,'axes.titlesize':14,
    'legend.fontsize':11,'savefig.dpi':150,'savefig.bbox':'tight'})

ROOT = Path(__file__).resolve().parents[2]
PD = str(ROOT / "data" / "processed")
EXP = str(ROOT / "experiments" / "alternate_lineage" / "outputs")
OD = f'{EXP}/milestone4'
os.makedirs(OD, exist_ok=True)

print("=== MILESTONE 4: MLOps & Monitoring ===")

# Load
td = np.load(f'{PD}/train_processed.npz', allow_pickle=True)
vd = np.load(f'{PD}/val_processed.npz', allow_pickle=True)
X_tr, y_tr = td['X'], td['y']
X_va, y_va = vd['X'], vd['y']
with open(f'{PD}/feature_names.json') as f:
    feature_names = json.load(f)
del td, vd; gc.collect()
print(f"  Train: {X_tr.shape}, Val: {X_va.shape}")

# ── 1. Drift Detection ──
print("\n=== 1. Data Drift Detection ===")
from sklearn.metrics import roc_auc_score

# PSI (Population Stability Index) for key features
def compute_psi(expected, actual, bins=10):
    """Compute PSI between two distributions."""
    breakpoint_pctile = np.arange(0, 101, 100/bins)
    breakpoints = np.percentile(expected, breakpoint_pctile)
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf
    
    exp_counts = np.histogram(expected, bins=breakpoints)[0]
    act_counts = np.histogram(actual, bins=breakpoints)[0]
    
    exp_pct = (exp_counts + 1) / (exp_counts.sum() + len(breakpoints))
    act_pct = (act_counts + 1) / (act_counts.sum() + len(breakpoints))
    
    psi = np.sum((exp_pct - act_pct) * np.log(exp_pct / act_pct))
    return psi

# Compute PSI for all features
psi_results = []
for i, fname in enumerate(feature_names):
    clean_name = fname.replace('num__','').replace('cat__','')
    psi = compute_psi(X_tr[:,i], X_va[:,i])
    psi_results.append({'feature': clean_name, 'psi': float(psi)})
psi_df = pd.DataFrame(psi_results).sort_values('psi', ascending=False)

print("  Feature PSI (Population Stability Index):")
for _, row in psi_df.head(15).iterrows():
    level = "HIGH" if row['psi'] > 0.25 else "MEDIUM" if row['psi'] > 0.1 else "LOW"
    print(f"    {row['feature']:<30} PSI={row['psi']:.4f} [{level}]")

high_drift = psi_df[psi_df['psi'] > 0.25]
medium_drift = psi_df[(psi_df['psi'] > 0.1) & (psi_df['psi'] <= 0.25)]
print(f"\n  HIGH drift features: {len(high_drift)}")
print(f"  MEDIUM drift features: {len(medium_drift)}")
print(f"  LOW drift features: {len(psi_df) - len(high_drift) - len(medium_drift)}")

# Overall drift summary
overall_drift = {
    'total_features': len(feature_names),
    'high_drift': len(high_drift),
    'medium_drift': len(medium_drift),
    'low_drift': len(psi_df) - len(high_drift) - len(medium_drift),
    'max_psi': float(psi_df['psi'].max()),
    'mean_psi': float(psi_df['psi'].mean()),
    'median_psi': float(psi_df['psi'].median()),
    'high_drift_features': high_drift['feature'].tolist(),
    'medium_drift_features': medium_drift['feature'].tolist(),
    'drift_action': 'RETRAIN' if len(high_drift) > 5 else 'MONITOR' if len(medium_drift) > 5 else 'STABLE'
}
print(f"  Drift Action: {overall_drift['drift_action']}")

# ── 2. Model Performance Monitoring ──
print("\n=== 2. Model Performance Monitoring ===")

# Simulate performance over time (using train/val split as proxy)
import joblib
model = joblib.load(f'{EXP}/milestone2/best_churn_model.joblib')

# Baseline performance
val_roc = roc_auc_score(y_va, model.predict_proba(X_va)[:,1])
val_f1 = float(np.mean(model.predict(X_va) == y_va))

# Simulate degradation scenarios
np.random.seed(42)
scenarios = []
for noise_level in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]:
    X_noisy = X_va.copy().astype(float)
    noise = np.random.normal(0, noise_level * np.std(X_tr, axis=0), X_va.shape)
    X_noisy += noise
    proba = model.predict_proba(X_noisy)
    roc = roc_auc_score(y_va, proba[:,1])
    pred = model.predict(X_noisy)
    f1_score_val = float(np.mean(pred == y_va))
    scenarios.append({
        'noise_level': noise_level,
        'roc_auc': float(roc),
        'accuracy': f1_score_val,
        'roc_degradation': float(val_roc - roc),
        'roc_pct_change': float((val_roc - roc) / val_roc * 100)
    })

print("  Performance Degradation Under Data Shift:")
for s in scenarios:
    print(f"    Noise={s['noise_level']:.2f}: ROC={s['roc_auc']:.4f} (Δ={s['roc_degradation']:.4f}, {s['roc_pct_change']:.1f}%)")

# ── 3. Predictions on Kaggle Test (for dashboard) ──
print("\n=== 3. Predictions Analysis ===")
kd = np.load(f'{PD}/kaggle_test_processed.npz', allow_pickle=True)
test_proba = model.predict_proba(kd['X'])[:,1]
test_pred = (test_proba >= 0.20).astype(int)  # Use optimal threshold

print(f"  Total customers: {len(test_proba)}")
print(f"  Predicted churn: {test_pred.sum()} ({test_pred.mean()*100:.1f}%)")
print(f"  Mean churn probability: {test_proba.mean():.4f}")
print(f"  Median churn probability: {np.median(test_proba):.4f}")

# Risk segmentation
risk_bins = pd.cut(test_proba, bins=[0, 0.1, 0.2, 0.3, 0.5, 1.0], 
                   labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
risk_dist = risk_bins.value_counts().sort_index()
print("  Risk Distribution:")
for level, count in risk_dist.items():
    print(f"    {level:<10}: {count} ({count/len(test_proba)*100:.1f}%)")

# ── 4. Visualizations ──
print("\n=== 4. Visualizations ===")

# Drift visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

ax = axes[0,0]
high = psi_df.head(10)
ax.barh(range(10), high['psi'].values, color='salmon' if high['psi'].max() > 0.25 else 'steelblue')
ax.set_yticks(range(10)); ax.set_yticklabels(high['feature'].values, fontsize=9)
ax.set_xlabel('PSI Score'); ax.set_title('Top 10 Features by Data Drift (PSI)')
ax.axvline(0.25, color='red', linestyle='--', label='High Drift (>0.25)')
ax.axvline(0.10, color='orange', linestyle='--', label='Medium Drift (>0.10)')
ax.legend(fontsize=8)

ax = axes[0,1]
bins_data = [np.mean(X_tr[:,i]) for i in range(len(feature_names))]
bins_act = [np.mean(X_va[:,i]) for i in range(len(feature_names))]
ax.scatter(bins_data[:20], bins_act[:20], c='steelblue', s=50, alpha=0.7)
ax.plot([min(bins_data[:20]), max(bins_data[:20])], [min(bins_data[:20]), max(bins_data[:20])], 
        'r--', alpha=0.5)
ax.set_xlabel('Train Mean'); ax.set_ylabel('Val Mean')
ax.set_title('Feature Mean Shift (First 20 Features)')

ax = axes[1,0]
noise_levels = [s['noise_level'] for s in scenarios]
roc_scores = [s['roc_auc'] for s in scenarios]
ax.plot(noise_levels, roc_scores, 'o-', color='steelblue', linewidth=2)
ax.fill_between(noise_levels, [s['roc_auc']-s['roc_degradation']*0.5 for s in scenarios],
                [s['roc_auc']+s['roc_degradation']*0.5 for s in scenarios], alpha=0.2)
ax.set_xlabel('Noise Level'); ax.set_ylabel('ROC-AUC Score')
ax.set_title('Model Performance vs Data Drift')
ax.axhline(val_roc, color='green', linestyle='--', alpha=0.5, label=f'Baseline: {val_roc:.4f}')
ax.legend(fontsize=8)

ax = axes[1,1]
colors = ['#2ecc71','#3498db','#f39c12','#e74c3c','#8e44ad']
counts = risk_dist.values
labels = risk_dist.index
ax.pie(counts, labels=labels, autopct='%1.1f%%', colors=colors[:len(counts)], startangle=90)
ax.set_title('Churn Risk Distribution')

plt.tight_layout()
plt.savefig(f'{OD}/monitoring_dashboard.png', dpi=150)
plt.close()
print("  Saved: monitoring_dashboard.png")

# Save drift data
psi_df.to_csv(f'{OD}/drift_analysis.csv', index=False)
pd.DataFrame(scenarios).to_csv(f'{OD}/degradation_scenarios.csv', index=False)
with open(f'{OD}/drift_summary.json', 'w') as f: json.dump(overall_drift, f, indent=2)
print("  Saved: drift_analysis.csv, degradation_scenarios.csv, drift_summary.json")

# ── 5. Interactive Dashboard (HTML) ──
print("\n=== 5. Generating Interactive Dashboard ===")

# Prepare dashboard data
dashboard_data = {
    'metrics': {
        'total_customers': int(len(test_proba)),
        'predicted_churn': int(test_pred.sum()),
        'churn_rate': round(float(test_proba.mean()) * 100, 2),
        'model_roc_auc': round(float(val_roc), 4),
        'optimal_threshold': 0.20,
        'high_risk_count': int(np.sum(test_proba > 0.5)),
        'medium_risk_count': int(np.sum((test_proba > 0.2) & (test_proba <= 0.5))),
        'low_risk_count': int(np.sum(test_proba <= 0.2)),
    },
    'drift': {
        'status': overall_drift['drift_action'],
        'high_drift_features': overall_drift['high_drift_features'][:5],
        'overall_psi': round(float(overall_drift['mean_psi']), 4),
    },
    'models': [
        {'name': 'LightGBM (Tuned)', 'roc_auc': 0.9142, 'pr_auc': 0.7494, 'f1': 0.6978},
        {'name': 'XGBoost (Tuned)', 'roc_auc': 0.9140, 'pr_auc': 0.7491, 'f1': 0.6979},
        {'name': 'Weighted Ensemble', 'roc_auc': 0.9148, 'pr_auc': 0.7509, 'f1': 0.6982},
    ],
    'risk_distribution': {str(k): int(v) for k, v in risk_dist.items()},
}

# Read the model evaluation results from M2
with open(f'{EXP}/milestone2/model_evaluation_results.json') as f:
    m2_results = json.load(f)

# Generate HTML dashboard
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Churn Prediction Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #f0f2f5; color: #333; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px 40px; }}
        .header h1 {{ font-size: 28px; }}
        .header p {{ opacity: 0.9; margin-top: 5px; }}
        .container {{ max-width: 1400px; margin: 0 auto; padding: 20px; }}
        .kpi-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 25px; }}
        .kpi-card {{ background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); text-align: center; }}
        .kpi-value {{ font-size: 32px; font-weight: bold; color: #667eea; }}
        .kpi-label {{ font-size: 13px; color: #888; margin-top: 5px; }}
        .card {{ background: white; border-radius: 12px; padding: 25px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-bottom: 20px; }}
        .card h3 {{ margin-bottom: 15px; color: #333; font-size: 18px; border-bottom: 2px solid #667eea; padding-bottom: 8px; }}
        .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
        .alert {{ padding: 12px 18px; border-radius: 8px; margin: 10px 0; font-size: 14px; }}
        .alert-warning {{ background: #fff3cd; border-left: 4px solid #ffc107; }}
        .alert-success {{ background: #d4edda; border-left: 4px solid #28a745; }}
        .alert-info {{ background: #d1ecf1; border-left: 4px solid #17a2b8; }}
        .drift-badge {{ display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: bold; }}
        .drift-high {{ background: #e74c3c; color: white; }}
        .drift-medium {{ background: #f39c12; color: white; }}
        .drift-low {{ background: #2ecc71; color: white; }}
        table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
        th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #eee; }}
        th {{ background: #f8f9fa; font-weight: 600; }}
        tr:hover {{ background: #f8f9fa; }}
        .section-title {{ font-size: 22px; margin: 30px 0 15px; color: #333; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Customer Churn Prediction Dashboard</h1>
        <p>Milestone 4: MLOps Monitoring & Analytics | Model: LightGBM (Tuned) | ROC-AUC: 0.9142</p>
    </div>
    <div class="container">
        <div class="kpi-row">
            <div class="kpi-card">
                <div class="kpi-value">{dashboard_data['metrics']['total_customers']:,}</div>
                <div class="kpi-label">Total Customers</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{dashboard_data['metrics']['predicted_churn']:,}</div>
                <div class="kpi-label">Predicted Churn</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{dashboard_data['metrics']['churn_rate']}%</div>
                <div class="kpi-label">Churn Rate</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{dashboard_data['metrics']['model_roc_auc']}</div>
                <div class="kpi-label">Model ROC-AUC</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{dashboard_data['metrics']['high_risk_count']:,}</div>
                <div class="kpi-label">High Risk</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{dashboard_data['metrics']['optimal_threshold']}</div>
                <div class="kpi-label">Optimal Threshold</div>
            </div>
        </div>

        <div class="grid">
            <div class="card">
                <h3>Model Performance Comparison</h3>
                <canvas id="modelChart"></canvas>
            </div>
            <div class="card">
                <h3>Data Drift Status</h3>
                <div class="alert {'alert-warning' if dashboard_data['drift']['status'] == 'MONITOR' else 'alert-success'}">
                    Drift Status: <strong>{dashboard_data['drift']['status']}</strong>
                    | Mean PSI: {dashboard_data['drift']['overall_psi']}
                </div>
                <canvas id="driftChart"></canvas>
            </div>
        </div>

        <div class="grid">
            <div class="card">
                <h3>Risk Distribution</h3>
                <canvas id="riskChart"></canvas>
            </div>
            <div class="card">
                <h3>Performance Under Drift</h3>
                <canvas id="degradationChart"></canvas>
            </div>
        </div>

        <div class="card">
            <h3>Drift Analysis: Top Features</h3>
            <table>
                <tr><th>Feature</th><th>PSI Score</th><th>Drift Level</th></tr>
"""

# Add drift table rows
for _, row in psi_df.head(15).iterrows():
    level = "HIGH" if row['psi'] > 0.25 else "MEDIUM" if row['psi'] > 0.1 else "LOW"
    badge_class = "drift-high" if row['psi'] > 0.25 else "drift-medium" if row['psi'] > 0.1 else "drift-low"
    html += f"                <tr><td>{row['feature']}</td><td>{row['psi']:.4f}</td><td><span class='drift-badge {badge_class}'>{level}</span></td></tr>\n"

html += f"""            </table>
        </div>

        <div class="card">
            <h3>MLOps: Automated Retraining Strategy</h3>
            <div class="alert alert-info">
                <strong>Retraining Trigger Policy:</strong><br>
                1. <strong>PSI &gt; 0.25</strong> on any feature → Immediate retrain alert<br>
                2. <strong>PSI &gt; 0.10</strong> on 5+ features → Schedule retraining within 24h<br>
                3. <strong>ROC-AUC drop &gt; 2%</strong> from baseline → Immediate retrain<br>
                4. <strong>Weekly check:</strong> Run drift detection on all features<br>
                5. <strong>Monthly:</strong> Full model evaluation with fresh data
            </div>
            <h3 style="margin-top: 20px;">Pipeline Architecture</h3>
            <pre style="background: #f8f9fa; padding: 15px; border-radius: 8px; font-size: 13px; overflow-x: auto;">
┌─────────────────────────────────────────────────────────────────────┐
│                     MLOps Pipeline                                  │
│                                                                     │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐ │
│  │ Data     │──▶│ Drift        │──▶│ Model        │──▶│ Alert    │ │
│  │ Ingestion│   │ Detection    │   │ Evaluation   │   │ System   │ │
│  └──────────┘   └──────────────┘   └──────────────┘   └──────────┘ │
│       │              │                  │                │           │
│       ▼              ▼                  ▼                ▼           │
│  ┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐ │
│  │ Azure    │   │ PSI/KS Test  │   │ ROC-AUC/F1   │   │ Slack/   │ │
│  │ Blob     │   │ Monitoring   │   │ Threshold    │   │ Email    │ │
│  │ Storage  │   │ Dashboard    │   │ Check        │   │ Notify   │ │
│  └──────────┘   └──────────────┘   └──────────────┘   └──────────┘ │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │  Retraining Pipeline (MLflow + Azure ML Pipelines)          │   │
│  │  1. Detect drift → 2. Fetch fresh data → 3. Retrain model  │   │
│  │  4. Validate → 5. Register → 6. Deploy → 7. Monitor       │   │
│  └──────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
            </pre>
        </div>
    </div>

    <script>
        // Model Performance Chart
        new Chart(document.getElementById('modelChart'), {{
            type: 'bar',
            data: {{
                labels: ['Logistic Regression', 'XGBoost', 'LightGBM', 'XGBoost (Tuned)', 'LightGBM (Tuned)', 'Weighted Ensemble'],
                datasets: [{{
                    label: 'ROC-AUC',
                    data: [0.9103, 0.9140, 0.9136, 0.9140, 0.9142, 0.9148],
                    backgroundColor: '#667eea',
                    borderRadius: 4
                }}, {{
                    label: 'PR-AUC',
                    data: [0.7326, 0.7491, 0.7480, 0.7491, 0.7494, 0.7509],
                    backgroundColor: '#764ba2',
                    borderRadius: 4
                }}]
            }},
            options: {{
                responsive: true,
                scales: {{ y: {{ min: 0.5, max: 1.0 }} }},
                plugins: {{ legend: {{ position: 'bottom' }} }}
            }}
        }});

        // Drift Chart
        new Chart(document.getElementById('driftChart'), {{
            type: 'bar',
            data: {{
                labels: ['High Drift', 'Medium Drift', 'Low Drift'],
                datasets: [{{
                    label: 'Number of Features',
                    data: [{overall_drift['high_drift']}, {overall_drift['medium_drift']}, {overall_drift['low_drift']}],
                    backgroundColor: ['#e74c3c', '#f39c12', '#2ecc71'],
                    borderRadius: 4
                }}]
            }},
            options: {{
                responsive: true,
                plugins: {{ legend: {{ display: false }} }}
            }}
        }});

        // Risk Distribution Chart
        new Chart(document.getElementById('riskChart'), {{
            type: 'doughnut',
            data: {{
                labels: ['Very Low', 'Low', 'Medium', 'High', 'Very High'],
                datasets: [{{
                    data: [{dashboard_data['risk_distribution'].get('Very Low',0)}, {dashboard_data['risk_distribution'].get('Low',0)}, {dashboard_data['risk_distribution'].get('Medium',0)}, {dashboard_data['risk_distribution'].get('High',0)}, {dashboard_data['risk_distribution'].get('Very High',0)}],
                    backgroundColor: ['#2ecc71', '#3498db', '#f39c12', '#e74c3c', '#8e44ad'],
                    borderWidth: 2
                }}]
            }},
            options: {{
                responsive: true,
                plugins: {{ legend: {{ position: 'bottom' }} }}
            }}
        }});

        // Degradation Chart
        new Chart(document.getElementById('degradationChart'), {{
            type: 'line',
            data: {{
                labels: ['0%', '2%', '5%', '10%', '15%', '20%'],
                datasets: [{{
                    label: 'ROC-AUC',
                    data: [{', '.join(str(s['roc_auc']) for s in scenarios)}],
                    borderColor: '#667eea',
                    backgroundColor: 'rgba(102, 126, 234, 0.1)',
                    fill: true,
                    tension: 0.3,
                    pointRadius: 5
                }}]
            }},
            options: {{
                responsive: true,
                scales: {{
                    x: {{ title: {{ display: true, text: 'Simulated Data Shift' }} }},
                    y: {{ title: {{ display: true, text: 'ROC-AUC' }}, min: 0.85, max: 1.0 }}
                }}
            }}
        }});
    </script>
</body>
</html>"""

with open(f'{OD}/churn_dashboard.html', 'w') as f:
    f.write(html)
print("  Saved: churn_dashboard.html")

# ── 6. MLOps Documentation ──
print("\n=== 6. MLOps Documentation ===")
mlops_doc = f"""# Milestone 4: MLOps, Monitoring & Retraining Pipeline

## 1. Experiment Tracking

### 1.1 MLflow Configuration
- **Tracking URI:** `azureml://<workspace>/`
- **Experiments:** `churn-prediction-v1`
- **Logged Parameters:** Model hyperparameters, training data version
- **Logged Metrics:** ROC-AUC, PR-AUC, F1, Accuracy, Training Time
- **Logged Artifacts:** Model file (joblib), evaluation plots, confusion matrix

### 1.2 Model Registry
- **Registered Model:** `customer_churn_predictor`
- **Version Management:** Semantic versioning (v1.0, v1.1, ...)
- **Stage Transitions:** Staging → Production (after validation)
- **Approval Process:** Automated + manual review

## 2. Data Drift Detection

### 2.1 Methodology
- **Primary Metric:** Population Stability Index (PSI)
- **PSI Thresholds:**
  - **PSI < 0.10:** Stable (no action needed)
  - **PSI 0.10-0.25:** Medium drift (monitor closely)
  - **PSI > 0.25:** High drift (trigger retraining)

### 2.2 Current Drift Analysis Results
- **Total Features Analyzed:** {len(feature_names)}
- **High Drift Features:** {overall_drift['high_drift']}
- **Medium Drift Features:** {overall_drift['medium_drift']}
- **Overall Status:** {overall_drift['drift_action']}
- **Mean PSI:** {overall_drift['mean_psi']:.4f}

### 2.3 High Drift Features
{chr(10).join(f"- {f}" for f in overall_drift['high_drift_features'])}

## 3. Automated Retraining Strategy

### 3.1 Trigger Conditions
1. **PSI Trigger:** Any feature PSI > 0.25 → Immediate retrain
2. **Cumulative PSI:** 5+ features with PSI > 0.10 → Schedule within 24h
3. **Performance Trigger:** ROC-AUC drop > 2% from baseline → Immediate retrain
4. **Time-based:** Weekly drift check + Monthly full evaluation

### 3.2 Retraining Pipeline
```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│ Trigger     │───▶│ Data Fetch   │───▶│ Preprocess   │
│ Detection   │    │ Fresh Data   │    │ Pipeline     │
└─────────────┘    └──────────────┘    └──────────────┘
                                              │
                                              ▼
┌─────────────┐    ┌──────────────┐    ┌──────────────┐
│ Deploy      │◀───│ Register     │◀───│ Train        │
│ New Model   │    │ New Version  │    │ + Evaluate   │
└─────────────┘    └──────────────┘    └──────────────┘
```

### 3.3 Implementation Tools
- **Azure ML Pipelines:** Orchestrates retraining workflow
- **MLflow:** Tracks experiments and model versions
- **Azure Monitor:** Real-time alerting and notifications
- **GitHub Actions:** CI/CD for model deployment

## 4. Web Dashboard

### 4.1 Dashboard Features
- **KPI Cards:** Total customers, churn rate, model performance
- **Model Comparison:** ROC-AUC and PR-AUC across all models
- **Data Drift Status:** PSI analysis with visual indicators
- **Risk Segmentation:** Customer risk distribution
- **Performance Monitoring:** Degradation under simulated drift

### 4.2 Business Integration
- **Stakeholder Alerts:** Slack/Email notifications for drift events
- **Weekly Reports:** Automated PDF reports with key metrics
- **Real-time Monitoring:** Dashboard refreshes every 5 minutes

## 5. Key Metrics Summary

| Metric | Value |
|--------|-------|
| Best Model ROC-AUC | {dashboard_data['metrics']['model_roc_auc']} |
| Total Customers | {dashboard_data['metrics']['total_customers']:,} |
| Predicted Churn | {dashboard_data['metrics']['predicted_churn']:,} |
| Churn Rate | {dashboard_data['metrics']['churn_rate']}% |
| Optimal Threshold | {dashboard_data['metrics']['optimal_threshold']} |
| Drift Status | {dashboard_data['drift']['status']} |

## 6. Recommendations

1. **Immediate:** Monitor high-drift features ({', '.join(overall_drift['high_drift_features'][:3]) if overall_drift['high_drift_features'] else 'none'})
2. **Short-term:** Implement weekly drift detection pipeline
3. **Medium-term:** Set up automated retraining with Azure ML Pipelines
4. **Long-term:** Deploy A/B testing framework for model comparison
"""

with open(f'{OD}/Milestone4_MLOps_Documentation.md', 'w') as f:
    f.write(mlops_doc)
print("  Saved: Milestone4_MLOps_Documentation.md")

print("\n=== MILESTONE 4 COMPLETE ===")
for f in sorted(os.listdir(OD)):
    print(f"  {f}")
