"""
Milestone 4 — Streamlit Dashboard for Churn Prediction System.

Run:
    streamlit run src/m4_dashboard/app.py

Pages:
    1. Churn KPI Overview — overall churn rate, at-risk count, revenue at risk
    2. Risk Segment Drill-down — churn rate by tenure, contract, payment, etc.
    3. Feature Importance Explorer — top features by gain & SHAP
    4. Drift Monitoring Panel — PSI / KS per feature, retrain trigger
    5. Single Customer Scorer — input a customer, get real-time prediction
"""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
# fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# Resolve project paths from this file: src/dashboard/app.py -> project root
ROOT = Path(__file__).resolve().parents[2]

PROC = ROOT / "data" / "processed"
MDL  = ROOT / "models"
REP  = ROOT / "metrics"
FIG  = ROOT / "figures"
ART  = ROOT / "data" / "artifacts"

import streamlit as st

st.set_page_config(
    page_title="Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Cache data loading ----------
@st.cache_data(ttl=300)
def load_data():
    tr = np.load(PROC / "train_processed.npz")
    va = np.load(PROC / "val_processed.npz")
    feature_names = json.load(open(PROC / "feature_names.json"))
    feature_names = feature_names[:tr["X"].shape[1]]
    return tr["X"], tr["y"], va["X"], va["y"], feature_names

@st.cache_data(ttl=300)
def load_artifacts():
    metrics = json.load(open(REP / "metrics.json"))
    threshold_cfg = json.load(open(REP / "threshold_config.json"))
    fi = json.load(open(REP / "feature_importance.json"))
    shap_insights = json.load(open(REP / "shap_insights.json"))
    drift_report = None
    drift_path = REP / "m4_drift_report.json"
    if drift_path.exists():
        drift_report = json.load(open(drift_path))
    eval_insights = None
    ei_path = REP / "m2_eval_insights.json"
    if ei_path.exists():
        eval_insights = json.load(open(ei_path))
    return metrics, threshold_cfg, fi, shap_insights, drift_report, eval_insights

X_tr, y_tr, X_va, y_va, FEATURE_NAMES = load_data()
METRICS, THRESHOLD_CFG, FI, SHAP_INSIGHTS, DRIFT_REPORT, EVAL_INSIGHTS = load_artifacts()

# Reconstruct categorical columns from one-hot for segment analysis
def group_onehot(cat_feats):
    groups = {}
    for f in cat_feats:
        if not f.startswith("cat__"): continue
        base = f.replace("cat__", "")
        if "_" not in base: continue
        col, val = base.split("_", 1)
        groups.setdefault(col, []).append((f, val))
    return groups

GROUPS = group_onehot(FEATURE_NAMES)

def reconstruct_cat_df(X, y):
    df = pd.DataFrame(index=range(len(X)))
    for col, members in GROUPS.items():
        cols = [m[0] for m in members]
        vals = [m[1] for m in members]
        idx_arr = X[:, [FEATURE_NAMES.index(c) for c in cols]].argmax(axis=1)
        max_arr = X[:, [FEATURE_NAMES.index(c) for c in cols]].max(axis=1)
        df[col] = np.where(max_arr > 0, np.array(vals)[idx_arr], "Unknown")
    df["__churn"] = y
    df["tenure"] = X[:, FEATURE_NAMES.index("num__tenure")]
    df["MonthlyCharges"] = X[:, FEATURE_NAMES.index("num__MonthlyCharges")]
    df["TotalCharges"] = X[:, FEATURE_NAMES.index("num__TotalCharges")]
    return df

VAL_DF = reconstruct_cat_df(X_va, y_va)

# ---------- Sidebar ----------
st.sidebar.title("📊 Churn Prediction Dashboard")
st.sidebar.markdown(f"**Model:** XGBoost v1.0.0")
st.sidebar.markdown(f"**Val ROC-AUC:** {METRICS['xgboost']['roc_auc']:.4f}")
st.sidebar.markdown(f"**Val PR-AUC:**  {METRICS['xgboost']['pr_auc']:.4f}")
st.sidebar.markdown(f"**Optimal threshold:** {THRESHOLD_CFG['optimal_threshold']:.3f}")
st.sidebar.markdown("---")
PAGE = st.sidebar.radio("Navigate", [
    "📊 KPI Overview",
    "🔍 Segment Drill-down",
    "🎯 Feature Importance",
    "⚠️ Drift Monitoring",
    "👤 Customer Scorer",
])

# ---------- Page 1: KPI Overview ----------
if PAGE == "📊 KPI Overview":
    st.title("📊 Churn KPI Overview")
    st.caption("Real-time snapshot of churn risk across the validation cohort (118,839 customers).")

    # Top KPIs
    n_customers = len(VAL_DF)
    actual_churn = int(VAL_DF["__churn"].sum())
    actual_churn_rate = actual_churn / n_customers

    # Load model probabilities (need to load the model itself)
    import joblib
    @st.cache_resource
    def load_model():
        return joblib.load(MDL / "best_model.pkl")
    model = load_model()
    probs = model.predict_proba(X_va)[:, 1]
    threshold = THRESHOLD_CFG["optimal_threshold"]
    at_risk = int((probs >= threshold).sum())
    high_risk = int((probs >= 0.4).sum())
    critical = int((probs >= 0.7).sum())
    avg_monthly = float(VAL_DF["MonthlyCharges"].mean())
    revenue_at_risk = float(VAL_DF.loc[probs >= threshold, "MonthlyCharges"].sum())
    revenue_critical = float(VAL_DF.loc[probs >= 0.7, "MonthlyCharges"].sum())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{n_customers:,}")
    col2.metric("Actual Churn Rate", f"{actual_churn_rate*100:.2f}%",
                delta=f"{actual_churn:,} churners")
    col3.metric("At-Risk (≥ threshold)", f"{at_risk:,}",
                delta=f"{at_risk/n_customers*100:.1f}% of base")
    col4.metric("Critical (≥ 0.7)", f"{critical:,}",
                delta=f"{critical/n_customers*100:.1f}% of base")

    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    col1.metric("Avg Monthly Charges", f"${avg_monthly:.2f}")
    col2.metric("Monthly Revenue at Risk", f"${revenue_at_risk:,.0f}",
                delta=f"{revenue_at_risk/(avg_monthly*n_customers)*100:.1f}% of MRR")
    col3.metric("Critical Revenue at Risk", f"${revenue_critical:,.0f}",
                delta=f"{revenue_critical/(avg_monthly*n_customers)*100:.1f}% of MRR")

    st.markdown("---")
    col1, col2 = st.columns(2)

    # Probability distribution
    with col1:
        st.subheader("Predicted Churn Probability Distribution")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(probs, bins=50, color="#5B9BD5", alpha=0.75, edgecolor="white")
        ax.axvline(threshold, color="#D9534F", lw=2, ls="--",
                   label=f"Threshold = {threshold:.3f}")
        ax.axvline(0.4, color="#F0AD4E", lw=1.5, ls="--", label="HIGH tier (0.4)")
        ax.axvline(0.7, color="#D9534F", lw=1.5, ls="--", label="CRITICAL tier (0.7)")
        ax.set_xlabel("Predicted churn probability")
        ax.set_ylabel("# customers")
        ax.set_title("Distribution of churn probabilities (validation set)")
        ax.legend(fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig, use_container_width=True)

    # Risk tier breakdown
    with col2:
        st.subheader("Customers by Risk Tier")
        tiers = pd.DataFrame({
            "tier": ["LOW (<0.15)","MEDIUM (0.15-0.4)","HIGH (0.4-0.7)","CRITICAL (≥0.7)"],
            "count": [
                int((probs < 0.15).sum()),
                int(((probs >= 0.15) & (probs < 0.4)).sum()),
                int(((probs >= 0.4) & (probs < 0.7)).sum()),
                int((probs >= 0.7).sum()),
            ],
            "color": ["#5CB85C","#F0AD4E","#ED7D31","#D9534F"],
        })
        tiers["pct"] = tiers["count"] / tiers["count"].sum() * 100
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bars = ax.bar(tiers["tier"], tiers["count"], color=tiers["color"],
                       edgecolor="white")
        for b, n, p in zip(bars, tiers["count"], tiers["pct"]):
            ax.text(b.get_x()+b.get_width()/2, n+max(tiers["count"])*0.01,
                    f"{n:,}\n({p:.1f}%)", ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel("# customers")
        ax.set_title("Customer distribution by risk tier")
        ax.spines[["top","right"]].set_visible(False)
        plt.xticks(rotation=15)
        st.pyplot(fig, use_container_width=True)

    # Model metrics summary
    st.markdown("---")
    st.subheader("Model Performance Summary")
    perf_col1, perf_col2, perf_col3, perf_col4, perf_col5 = st.columns(5)
    m = METRICS["xgboost"]
    perf_col1.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
    perf_col2.metric("PR-AUC",  f"{m['pr_auc']:.4f}")
    perf_col3.metric("F1",      f"{m['f1']:.4f}")
    perf_col4.metric("Precision", f"{m['precision']:.4f}")
    perf_col5.metric("Recall",    f"{m['recall']:.4f}")

    st.markdown(f"""
    **Business impact at optimal threshold (t={threshold:.3f}):**
    - Expected net value: **${THRESHOLD_CFG['threshold_curve_summary']['best_ev']:,.0f}** on validation cohort
    - Captures **{THRESHOLD_CFG['threshold_curve_summary']['best_recall']*100:.1f}%** of churners
    - Intervention cost per customer: **${THRESHOLD_CFG['business_assumptions']['intervention_cost_per_customer']:.0f}**
    - Value per saved churner: **${THRESHOLD_CFG['business_assumptions']['saved_churner_value']:.0f}**
    """)

# ---------- Page 2: Segment Drill-down ----------
elif PAGE == "🔍 Segment Drill-down":
    st.title("🔍 Risk Segment Drill-down")
    st.caption("Churn rate by customer segment — identify retention opportunities.")

    seg_col1, seg_col2 = st.columns([1, 2])
    with seg_col1:
        segment = st.selectbox("Choose segment", [
            "Contract", "tenure_group", "InternetService", "PaymentMethod",
            "OnlineSecurity", "TechSupport", "PaperlessBilling", "Dependents",
            "Partner", "SeniorCitizen", "StreamingTV",
        ])
    with seg_col2:
        sort_by = st.radio("Sort by", ["Churn rate (desc)", "Segment size (desc)"],
                            horizontal=True)

    # Compute churn rate by segment
    rates = VAL_DF.groupby(segment)["__churn"].agg(["mean","count"]).reset_index()
    rates["mean"] = rates["mean"] * 100
    if "desc" in sort_by.lower():
        if "churn" in sort_by.lower():
            rates = rates.sort_values("mean", ascending=False)
        else:
            rates = rates.sort_values("count", ascending=False)

    col1, col2 = st.columns([2, 1])
    with col1:
        fig, ax = plt.subplots(figsize=(11, 5.5))
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.85, len(rates)))
        bars = ax.barh(range(len(rates)), rates["mean"], color=colors, edgecolor="white")
        ax.set_yticks(range(len(rates)))
        ax.set_yticklabels(rates[segment], fontsize=10)
        ax.invert_yaxis()
        for i, (r, n) in enumerate(zip(rates["mean"], rates["count"])):
            ax.text(r + 0.5, i, f"{r:.1f}%  (n={n:,})", va="center", fontsize=9)
        ax.set_xlabel("Churn rate (%)")
        ax.set_title(f"Churn rate by {segment}", fontsize=12, fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.subheader("Segment Details")
        st.dataframe(rates.rename(columns={"mean":"Churn rate (%)","count":"N"}))

    # Cross-tab: contract × payment
    st.markdown("---")
    st.subheader("Cross-Tab: Contract × Payment Method")
    cross = pd.crosstab(VAL_DF["Contract"], VAL_DF["PaymentMethod"],
                         values=VAL_DF["__churn"], aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(11, 4.5))
    sns_heatmap_data = cross.fillna(0)
    import seaborn as sns
    sns.heatmap(sns_heatmap_data, annot=True, fmt=".1f", cmap="RdYlGn_r",
                ax=ax, cbar_kws={"label":"Churn rate (%)"}, linewidths=0.5)
    ax.set_title("Churn rate (%) by Contract × Payment Method", fontweight="bold")
    plt.xticks(rotation=20, ha="right")
    st.pyplot(fig, use_container_width=True)

    # Tenure vs monthly charges (scatter colored by churn)
    st.markdown("---")
    st.subheader("Tenure vs Monthly Charges (colored by churn)")
    sample = VAL_DF.sample(min(5000, len(VAL_DF)), random_state=42)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for label, color, name in [(0, "#4C9F70", "Non-churn"), (1, "#D9534F", "Churn")]:
        sub = sample[sample["__churn"]==label]
        ax.scatter(sub["tenure"], sub["MonthlyCharges"], c=color, alpha=0.4,
                   s=15, label=name, edgecolors="none")
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Monthly Charges ($)")
    ax.set_title("Tenure vs Monthly Charges (5k sample)", fontweight="bold")
    ax.legend()
    ax.spines[["top","right"]].set_visible(False)
    st.pyplot(fig, use_container_width=True)

# ---------- Page 3: Feature Importance ----------
elif PAGE == "🎯 Feature Importance":
    st.title("🎯 Feature Importance Explorer")
    st.caption("What drives churn? Top features by XGBoost gain and SHAP value.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top 20 Features (XGBoost Gain)")
        top20 = pd.DataFrame(FI["xgboost_top20"])
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(range(len(top20)), top20["importance"], color="#5B9BD5")
        ax.set_yticks(range(len(top20)))
        ax.set_yticklabels(top20["feature"], fontsize=9)
        ax.invert_yaxis()
        for i, v in enumerate(top20["importance"]):
            ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
        ax.set_xlabel("Importance (gain)")
        ax.set_title("Top 20 — XGBoost Feature Importance", fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.subheader("Top 10 Features (SHAP mean |value|)")
        shap_top = pd.DataFrame(SHAP_INSIGHTS["top_features_shap"])
        # Color by direction
        colors = ["#D9534F" if "increases" in d else "#4C9F70"
                  for d in shap_top["direction"]]
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(range(len(shap_top)), shap_top["mean_abs_shap"], color=colors)
        ax.set_yticks(range(len(shap_top)))
        ax.set_yticklabels(shap_top["feature"], fontsize=9)
        ax.invert_yaxis()
        for i, v in enumerate(shap_top["mean_abs_shap"]):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Top 10 — SHAP Feature Importance\n(red = increases churn, green = decreases)",
                     fontweight="bold", fontsize=11)
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Feature Interpretation Guide")
    st.markdown("""
    The model's top predictive features align tightly with EDA findings:

    | Feature | Direction | Business insight |
    |---------|-----------|------------------|
    | Contract = Month-to-month | ↑ churn | Lock customers into longer contracts via loyalty incentives |
    | Tenure (low) | ↑ churn | First 12 months are critical — onboarding program needed |
    | InternetService = Fiber optic | ↑ churn | Investigate fiber service quality / pricing |
    | PaymentMethod = Electronic check | ↑ churn | Push auto-pay adoption with discount |
    | OnlineSecurity / TechSupport = No | ↑ churn | Bundle these add-ons as retention lever |
    | Contract = Two year | ↓ churn | Long contracts are protective |
    """)

# ---------- Page 4: Drift Monitoring ----------
elif PAGE == "⚠️ Drift Monitoring":
    st.title("⚠️ Drift Monitoring Panel")
    st.caption("Population Stability Index (PSI) and KS test per feature, with retrain triggers.")

    if DRIFT_REPORT is None:
        st.warning("No drift report found. Run `python scripts/m4_drift_detect.py` first.")
    else:
        summary = DRIFT_REPORT["summary"]
        decision = DRIFT_REPORT["retrain_decision"]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Features Checked", summary["n_features_checked"])
        col2.metric("Major Drift", summary["n_major_drift"],
                     delta="⚠️" if summary["n_major_drift"] > 0 else "✅")
        col3.metric("Minor Drift", summary["n_minor_drift"])
        col4.metric("Retrain Triggers", summary["n_retrain_triggers"])

        st.markdown("---")
        if decision["should_retrain"]:
            st.error(f"🚨 **RETRAINING RECOMMENDED**\n\n{decision['reason']}\n\n**Action:** {decision['recommended_action']}")
        else:
            st.success(f"✅ No retraining needed.\n\n{decision['reason']}")

        st.markdown("---")
        st.subheader("Top 10 Drifted Features (by PSI)")
        top_df = pd.DataFrame(DRIFT_REPORT["top_drifted_features"])
        st.dataframe(top_df[["feature","psi","ks_statistic","drift_severity","retrain_trigger"]])

        # PSI bar chart
        fig, ax = plt.subplots(figsize=(11, 5.5))
        sev_colors = {"major":"#D9534F","minor":"#F0AD4E","none":"#5CB85C"}
        colors = [sev_colors[s] for s in top_df["drift_severity"]]
        ax.barh(range(len(top_df)), top_df["psi"], color=colors)
        ax.set_yticks(range(len(top_df)))
        ax.set_yticklabels(top_df["feature"], fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0.10, color="orange", ls="--", lw=1, label="warn (0.10)")
        ax.axvline(0.25, color="red", ls="--", lw=1, label="alert (0.25)")
        for i, v in enumerate(top_df["psi"]):
            ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
        ax.set_xlabel("PSI")
        ax.set_title("Top 10 Drifted Features — PSI", fontweight="bold")
        ax.legend(loc="lower right", fontsize=9)
        ax.spines[["top","right"]].set_visible(False)
        st.pyplot(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("Retraining Strategy")
        st.markdown("""
        **Trigger conditions** (any one fires retraining):
        - **1+ feature** with PSI ≥ 0.25 (major drift)
        - **5+ features** with PSI ≥ 0.10 (cumulative minor drift)
        - **AUC drop ≥ 0.03** on labeled recent data vs. reference

        **Retraining pipeline:**
        1. Drift monitor evaluates nightly batch (2 AM UTC)
        2. If trigger fires → automated retraining job starts
        3. New model trained, logged to MLflow as new version
        4. Champion/challenger A/B test on 5% traffic for 24h
        5. If new model wins (Δ AUC ≥ 0.005) → promote to production
        6. Else → keep current model, alert MLOps team

        **Rollback:** Any production model can be rolled back to previous MLflow
        version via the model registry alias system.
        """)

# ---------- Page 5: Customer Scorer ----------
elif PAGE == "👤 Customer Scorer":
    st.title("👤 Single Customer Scorer")
    st.caption("Input a customer's raw Telco features and get a real-time churn prediction.")

    # Try to connect to the FastAPI service; fall back to in-process scoring
    @st.cache_resource
    def load_local_model():
        import joblib
        return joblib.load(MDL / "best_model.pkl"), joblib.load(ART / "preprocessing_pipeline.joblib")

    use_api = st.checkbox("Use live API (localhost:8000)", value=False)
    if use_api:
        api_url = st.text_input("API URL", "http://localhost:8000")

    with st.form("scorer_form"):
        st.markdown("### Customer Profile")
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Female","Male"])
            senior = st.selectbox("Senior Citizen", [0,1])
            partner = st.selectbox("Partner", ["Yes","No"])
            dependents = st.selectbox("Dependents", ["Yes","No"])
            tenure = st.slider("Tenure (months)", 0, 72, 12)
        with col2:
            phone = st.selectbox("Phone Service", ["Yes","No"])
            multi = st.selectbox("Multiple Lines", ["Yes","No","No phone service"])
            internet = st.selectbox("Internet Service", ["DSL","Fiber optic","No"])
            online_sec = st.selectbox("Online Security", ["Yes","No","No internet service"])
            online_bak = st.selectbox("Online Backup", ["Yes","No","No internet service"])
        with col3:
            dev_prot = st.selectbox("Device Protection", ["Yes","No","No internet service"])
            tech_sup = st.selectbox("Tech Support", ["Yes","No","No internet service"])
            stream_tv = st.selectbox("Streaming TV", ["Yes","No","No internet service"])
            stream_mv = st.selectbox("Streaming Movies", ["Yes","No","No internet service"])

        col1, col2, col3 = st.columns(3)
        with col1:
            contract = st.selectbox("Contract", ["Month-to-month","One year","Two year"])
        with col2:
            paperless = st.selectbox("Paperless Billing", ["Yes","No"])
        with col3:
            payment = st.selectbox("Payment Method", [
                "Bank transfer (automatic)","Credit card (automatic)",
                "Electronic check","Mailed check"])

        col1, col2 = st.columns(2)
        with col1:
            monthly = st.slider("Monthly Charges ($)", 0.0, 200.0, 50.0, step=0.5)
        with col2:
            total = st.slider("Total Charges ($)", 0.0, 10000.0, 1000.0, step=10.0)

        submitted = st.form_submit_button("🔮 Predict Churn Risk", use_container_width=True)

    if submitted:
        customer = {
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multi, "InternetService": internet,
            "OnlineSecurity": online_sec, "OnlineBackup": online_bak,
            "DeviceProtection": dev_prot, "TechSupport": tech_sup,
            "StreamingTV": stream_tv, "StreamingMovies": stream_mv,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": total,
        }
        if use_api:
            try:
                import urllib.request
                req = urllib.request.Request(f"{api_url}/predict",
                    data=json.dumps(customer).encode(), method="POST")
                req.add_header("Content-Type","application/json")
                with urllib.request.urlopen(req, timeout=10) as r:
                    result = json.loads(r.read())
            except Exception as e:
                st.error(f"API call failed: {e}")
                result = None
        else:
            # Score in-process
            from main import _to_df, _preprocess, _top_drivers, risk_tier
            model, pipeline = load_local_model()
            # df = _to_df(type("C", (), customer)())  # cheap object hack
            class DummyCustomer:
              def __init__(self, cust_dict):
                 self.cust_dict = cust_dict
              def model_dump(self):
                 return self.cust_dict

            df = _to_df(DummyCustomer(customer))
            # Actually let's just build the DataFrame directly
            
            import pandas as pd
            rec = customer.copy()
            df = pd.DataFrame([rec])
            from main import _engineer_features
            df = _engineer_features(df)
            X = _preprocess(df)
            if hasattr(X, "toarray"):
                X = X.toarray()
            prob = float(model.predict_proba(X)[0, 1])
            threshold = THRESHOLD_CFG["optimal_threshold"]
            drivers = _top_drivers(X[0], top_k=5)
            result = {
                "churn_probability": prob,
                "churn_label": int(prob >= threshold),
                "threshold_used": threshold,
                "risk_tier": risk_tier(prob),
                "top_drivers": drivers,
                "model_version": "xgboost-v1.0.0",
            }

        if result:
            prob = result["churn_probability"]
            tier = result["risk_tier"]
            tier_color = {"CRITICAL":"#D9534F","HIGH":"#ED7D31",
                          "MEDIUM":"#F0AD4E","LOW":"#5CB85C"}[tier]

            st.markdown("---")
            st.markdown(f"""
            <div style="background:{tier_color};padding:24px;border-radius:12px;color:white;text-align:center;">
                <h2 style="margin:0;color:white;">Predicted Churn Probability: {prob*100:.2f}%</h2>
                <h3 style="margin:8px 0 0 0;color:white;">Risk Tier: {tier}</h3>
                <p style="margin:8px 0 0 0;opacity:0.9;">
                    Threshold: {result['threshold_used']:.3f} |
                    Label: {'CHURN' if result['churn_label']==1 else 'NON-CHURN'} |
                    Model: {result['model_version']}
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            st.subheader("Top Feature Drivers")
            drivers_df = pd.DataFrame(result.get("top_drivers", []))
            if len(drivers_df):
                st.dataframe(drivers_df[["feature","value","direction","contribution_score"]])

            st.markdown("---")
            st.subheader("Recommended Action")
            actions = {
                "CRITICAL": "🚨 Immediate retention call + targeted offer (waive 1 month or free upgrade). Customer success team should reach out within 24 hours.",
                "HIGH":     "📞 Loyalty team outreach within 7 days. Offer 6-month contract extension with discount.",
                "MEDIUM":   "📧 Automated email with retention offer (e.g., 3-month discount on add-on services).",
                "LOW":      "✅ Standard service. Monitor in next scoring cycle.",
            }
            st.info(actions[tier])
