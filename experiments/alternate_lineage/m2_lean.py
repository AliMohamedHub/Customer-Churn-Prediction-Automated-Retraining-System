"""
Milestone 2: Model Development & Evaluation
NO Random Forest (memory issues). Uses LR, XGBoost, LightGBM only.
Produces all deliverables: models, visualizations, threshold opt, Kaggle submission.
"""
import numpy as np, pandas as pd, json, time, os, warnings, gc, sys
from pathlib import Path
sys.stdout.reconfigure(line_buffering=True)
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                              f1_score, precision_recall_curve, roc_curve)
from sklearn.model_selection import StratifiedKFold
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white',
    'font.family':'DejaVu Sans','font.size':11,'axes.labelsize':13,'axes.titlesize':14,
    'legend.fontsize':11,'savefig.dpi':150,'savefig.bbox':'tight'})

ROOT = Path(__file__).resolve().parents[2]
PD = str(ROOT / "data" / "processed")
EXP = str(ROOT / "experiments" / "alternate_lineage" / "outputs")
OD = f'{EXP}/milestone2'
os.makedirs(OD, exist_ok=True)

print("=== MILESTONE 2 ===")

# Load
td = np.load(f'{PD}/train_processed.npz', allow_pickle=True)
vd = np.load(f'{PD}/val_processed.npz', allow_pickle=True)
X_tr, y_tr = td['X'], td['y']
X_va, y_va = vd['X'], vd['y']
with open(f'{PD}/feature_names.json') as f:
    feature_names = json.load(f)
del td, vd; gc.collect()
print(f"  Train: {X_tr.shape}, Val: {X_va.shape}")

spw = np.sum(y_tr==0)/np.sum(y_tr==1)
models = {}; results = {}; times = {}

# ── 1. Logistic Regression ──
print("[1/3] LR..."); t0=time.time()
lr = LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', random_state=42)
lr.fit(X_tr, y_tr); models['LR'] = lr; times['Logistic Regression'] = time.time()-t0
gc.collect()

# ── 2. XGBoost default ──
print("[2/3] XGBoost..."); t0=time.time()
xm = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
    colsample_bytree=0.8, scale_pos_weight=spw, eval_metric='auc', n_jobs=-1, random_state=42)
xm.fit(X_tr, y_tr); models['XGB'] = xm; times['XGBoost'] = time.time()-t0
gc.collect()

# XGBoost tuned
print("    Tuned XGBoost...")
xp = xgb.XGBClassifier(n_estimators=500, max_depth=7, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=1, eval_metric='auc', scale_pos_weight=spw,
    n_jobs=-1, random_state=42)
xp.fit(X_tr, y_tr); models['XGB_T'] = xp
del xm; gc.collect()

# ── 3. LightGBM default ──
print("[3/3] LightGBM..."); t0=time.time()
lm = lgb.LGBMClassifier(n_estimators=300, max_depth=7, learning_rate=0.05, num_leaves=31,
    subsample=0.8, colsample_bytree=0.8, is_unbalance=True, verbose=-1, n_jobs=-1, random_state=42)
lm.fit(X_tr, y_tr); models['LGB'] = lm; times['LightGBM'] = time.time()-t0
gc.collect()

# LightGBM tuned
print("    Tuned LightGBM...")
lp = lgb.LGBMClassifier(n_estimators=500, max_depth=-1, learning_rate=0.05, num_leaves=50,
    subsample=0.8, colsample_bytree=0.8, min_child_samples=20, is_unbalance=True,
    verbose=-1, n_jobs=-1, random_state=42)
lp.fit(X_tr, y_tr); models['LGB_T'] = lp
del lm; gc.collect()

times['XGBoost (Tuned)'] = times['XGBoost']
times['LightGBM (Tuned)'] = times['LightGBM']

# ── Evaluate ──
print("\n=== Evaluation ===")
km = {'Logistic Regression':'LR','XGBoost':'XGB','XGBoost (Tuned)':'XGB_T',
      'LightGBM':'LGB','LightGBM (Tuned)':'LGB_T'}

for name in km:
    k = km[name]; proba = models[k].predict_proba(X_va); pred = models[k].predict(X_va)
    roc = roc_auc_score(y_va, proba[:,1]); pr = average_precision_score(y_va, proba[:,1])
    cm = confusion_matrix(y_va, pred); f1 = f1_score(y_va, pred); tn,fp,fn,tp = cm.ravel()
    acc = (tp+tn)/cm.sum(); prec = tp/(tp+fp) if (tp+fp)>0 else 0; rec = tp/(tp+fn) if (tp+fn)>0 else 0
    results[name] = {'model':name,'roc_auc':float(roc),'pr_auc':float(pr),'f1':float(f1),
        'accuracy':float(acc),'precision':float(prec),'recall':float(rec),'confusion_matrix':cm.tolist(),
        'best_params':{'default':True} if '(Tuned)' not in name else {'tuned':True}}
    print(f"  {name:<25} ROC={roc:.4f} PR={pr:.4f} F1={f1:.4f} Acc={acc:.4f}")

best = max(results, key=lambda k: results[k]['roc_auc'])
print(f"\n  Best: {best} ({results[best]['roc_auc']:.4f})")

# ── Threshold ──
print("\n=== Threshold Optimization ===")
thresh_results = {}
for name in results:
    pp = models[km[name]].predict_proba(X_va)[:,1]
    ths = np.linspace(0.05,0.95,90); bt,bf=0.5,0
    for th in ths:
        yp=(pp>=th).astype(int); tp=np.sum((yp==1)&(y_va==1));fp=np.sum((yp==1)&(y_va==0));fn=np.sum((yp==0)&(y_va==1))
        p=tp/(tp+fp) if (tp+fp)>0 else 0;r=tp/(tp+fn) if (tp+fn)>0 else 0
        f2=5*p*r/(4*p+r) if (p+r)>0 else 0
        if f2>bf: bf,bt=f2,th
    yp=(pp>=bt).astype(int)
    thresh_results[name] = {'optimal_threshold':float(bt),'f2':float(bf),'f1':float(f1_score(y_va,yp)),'roc_auc':results[name]['roc_auc']}
    print(f"  {name}: thr={bt:.2f} F2={bf:.4f} F1={thresh_results[name]['f1']:.4f}")

# ── CV ──
print("\n=== CV (3-fold, 10% sample) ===")
np.random.seed(42)
idx = np.random.choice(len(X_tr), size=int(0.10*len(X_tr)), replace=False)
Xs, ys = X_tr[idx], y_tr[idx]
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
cv_res = {}
for name in ['XGBoost (Tuned)','LightGBM (Tuned)']:
    scores, prs = [], []
    for ti, testi in cv3.split(Xs, ys):
        m = type(models[km[name]])(**models[km[name]].get_params())
        m.fit(Xs[ti], ys[ti]); p = m.predict_proba(Xs[testi])[:,1]
        scores.append(roc_auc_score(ys[testi], p)); prs.append(average_precision_score(ys[testi], p))
    scores, prs = np.array(scores), np.array(prs)
    print(f"  {name}: ROC={scores.mean():.4f}±{scores.std():.4f} PR={prs.mean():.4f}±{prs.std():.4f}")
    cv_res[name] = {'roc_auc_mean':float(scores.mean()),'roc_auc_std':float(scores.std()),
        'pr_auc_mean':float(prs.mean()),'pr_auc_std':float(prs.std())}

# ── Save ──
print("\n=== Saving ===")
bk = km[best]
joblib.dump(models[bk], f'{OD}/best_churn_model.joblib')
with open(f'{OD}/model_evaluation_results.json','w') as f: json.dump(results,f,indent=2)
with open(f'{OD}/threshold_optimization.json','w') as f: json.dump(thresh_results,f,indent=2)
with open(f'{OD}/cross_validation_results.json','w') as f: json.dump(cv_res,f,indent=2)
print("  Saved: model, results, thresholds, CV")

# Kaggle
kd = np.load(f'{PD}/kaggle_test_processed.npz', allow_pickle=True)
tp_ = models[bk].predict_proba(kd['X'])[:,1]
pd.DataFrame({'id':kd['ids'],'target':tp_}).to_csv(f'{OD}/kaggle_submission.csv', index=False)
print(f"  Kaggle: {len(kd['ids'])} rows, pos_rate={tp_.mean():.4f}")

# ── Visualizations ──
print("\n=== Visualizations ===")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
ax = axes[0,0]
for name in ['Logistic Regression','XGBoost','LightGBM']:
    fpr,tpr,_=roc_curve(y_va, models[km[name]].predict_proba(X_va)[:,1])
    ax.plot(fpr,tpr,linewidth=2,label=f"{name} ({results[name]['roc_auc']:.4f})")
ax.plot([0,1],[0,1],'k--',alpha=0.3); ax.set_xlabel('FPR'); ax.set_ylabel('TPR'); ax.set_title('ROC Curves'); ax.legend(fontsize=8)

ax = axes[0,1]
for name in ['Logistic Regression','XGBoost','LightGBM']:
    p,r,_=precision_recall_curve(y_va, models[km[name]].predict_proba(X_va)[:,1])
    ax.plot(r,p,linewidth=2,label=f"{name} ({results[name]['pr_auc']:.4f})")
ax.set_xlabel('Recall'); ax.set_ylabel('Precision'); ax.set_title('PR Curves'); ax.legend(fontsize=8)

ax = axes[0,2]; xs=np.arange(3); w=0.15
for i,(n,r) in enumerate(results.items()):
    ax.bar(xs+i*w,[r['roc_auc'],r['pr_auc'],r['f1']],w,label=n,alpha=0.85)
ax.set_xticks(xs+w*1.5); ax.set_xticklabels(['ROC-AUC','PR-AUC','F1']); ax.set_ylabel('Score')
ax.set_title('Performance Comparison'); ax.set_ylim(0.5,1.0); ax.legend(fontsize=7,loc='lower left')

ax = axes[1,0]; cm = confusion_matrix(y_va, models[bk].predict(X_va))
im = ax.imshow(cm, cmap='Blues'); ax.set_title(f'Confusion Matrix — {best}')
ax.set_xticks([0,1]); ax.set_xticklabels(['No Churn','Churn'])
ax.set_yticks([0,1]); ax.set_yticklabels(['No Churn','Churn'])
for i in range(2):
    for j in range(2): ax.text(j,i,f'{cm[i,j]}\n({cm[i,j]/cm.sum()*100:.1f}%)',ha='center',va='center',fontsize=12,fontweight='bold')
plt.colorbar(im, ax=ax)

ax = axes[1,1]; ax.barh(list(times.keys()), list(times.values()), color='steelblue')
ax.set_xlabel('Training Time (s)'); ax.set_title('Training Time')

ax = axes[1,2]; imp = models[bk].feature_importances_
ti = np.argsort(imp)[-15:]; names = [feature_names[i] for i in ti]
clean = [n.replace('num__','').replace('cat__','') for n in names]
ax.barh(range(15), imp[ti], color='darkorange'); ax.set_yticks(range(15)); ax.set_yticklabels(clean, fontsize=9)
ax.set_xlabel('Importance'); ax.set_title(f'Top 15 Features — {best}')
plt.tight_layout(); plt.savefig(f'{OD}/model_evaluation_overview.png', dpi=150); plt.close()
print("  Saved: model_evaluation_overview.png")

fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5))
for name in ['XGBoost (Tuned)','LightGBM (Tuned)']:
    pp = models[km[name]].predict_proba(X_va)[:,1]; ths = np.linspace(0.05,0.95,90); f2s=[]
    for th in ths:
        yp=(pp>=th).astype(int); tp=np.sum((yp==1)&(y_va==1));fp=np.sum((yp==1)&(y_va==0));fn=np.sum((yp==0)&(y_va==1))
        p=tp/(tp+fp) if (tp+fp)>0 else 0;r=tp/(tp+fn) if (tp+fn)>0 else 0
        f2s.append(5*p*r/(4*p+r) if (p+r)>0 else 0)
    axes2[0].plot(ths, f2s, linewidth=2, label=name)
axes2[0].set_xlabel('Threshold'); axes2[0].set_ylabel('F2 Score'); axes2[0].set_title('F2 vs Threshold')
axes2[0].axvline(0.5, color='gray', linestyle='--', alpha=0.5, label='Default'); axes2[0].legend(fontsize=8)

best_n = max(thresh_results, key=lambda k: thresh_results[k]['f2'])
pp = models[km[best_n]].predict_proba(X_va)[:,1]; ths = np.linspace(0.05,0.95,90); precs, recs = [], []
for th in ths:
    yp=(pp>=th).astype(int); tp=np.sum((yp==1)&(y_va==1));fp=np.sum((yp==1)&(y_va==0));fn=np.sum((yp==0)&(y_va==1))
    precs.append(tp/(tp+fp) if (tp+fp)>0 else 0); recs.append(tp/(tp+fn) if (tp+fn)>0 else 0)
axes2[1].plot(ths, precs, 'b-', linewidth=2, label='Precision'); axes2[1].plot(ths, recs, 'r-', linewidth=2, label='Recall')
axes2[1].set_xlabel('Threshold'); axes2[1].set_ylabel('Score'); axes2[1].set_title(f'Precision & Recall\n({best_n})')
axes2[1].axvline(thresh_results[best_n]['optimal_threshold'], color='green', linestyle='--',
                 label=f'Opt: {thresh_results[best_n]["optimal_threshold"]:.2f}'); axes2[1].legend(fontsize=8)

ths = np.linspace(0.05,0.95,90); costs = []
for th in ths:
    yp=(pp>=th).astype(int); fn=np.sum((yp==0)&(y_va==1));fp=np.sum((yp==1)&(y_va==0))
    costs.append(fn*200+fp*50)
axes2[2].plot(ths, costs, 'g-', linewidth=3); axes2[2].set_xlabel('Threshold'); axes2[2].set_ylabel('Cost ($)')
axes2[2].set_title('Business Cost vs Threshold')
axes2[2].axvline(thresh_results[best_n]['optimal_threshold'], color='red', linestyle='--',
                 label=f'Opt: {thresh_results[best_n]["optimal_threshold"]:.2f}'); axes2[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f'{OD}/threshold_optimization.png', dpi=150); plt.close()
print("  Saved: threshold_optimization.png")

print("\n=== MILESTONE 2 COMPLETE ===")
for f in sorted(os.listdir(OD)):
    print(f"  {f}")
