"""
pages/owner_pages.py - All Startup Owner tab renderers
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os, base64
from io import BytesIO
from PIL import Image

from database import load_master, load_startups, save_startup
from models.ml_models import (
    train_all_models, predict_failure, predict_growth,
    get_feature_importance, models_trained, train_growth_model,
    cluster_label, FEATURE_COLS,
)
from utils.helpers import (
    bar_chart, line_chart, pie_chart, heatmap_corr,
    feature_importance_chart, gauge_chart, RISK_COLORS, STATUS_COLORS,
    FEATURE_COLS as FEAT_COLS,
)


# ─────────────────────────────────────────
# 1. HOME
# ─────────────────────────────────────────

def render_home():
    st.title("🏠 Welcome to StartupSense AI")
    st.markdown("""
    <div style="background:linear-gradient(135deg,#667eea20,#764ba220);
        border-radius:1rem;padding:1.5rem;margin-bottom:1rem;">
        <h3>Your Intelligent Startup Risk & Growth Platform</h3>
        <p style="color:#555;">
        StartupSense AI uses advanced machine learning to help startup founders understand
        their risk exposure, predict failure probability, and receive actionable recommendations
        to improve their chances of success.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    df = load_master()
    c1.metric("📊 Startups in Dataset", f"{len(df):,}")
    c2.metric("✅ Active", f"{(df['Startup_Status']=='Active').sum():,}")
    c3.metric("❌ Failed", f"{(df['Startup_Status']=='Failed').sum():,}")
    c4.metric("🏭 Sectors", df['Sector'].nunique())

    st.markdown("### 🧭 What you can do")
    cols = st.columns(3)
    features = [
        ("📊 Explore Data", "Filter and analyze the India startup ecosystem dataset"),
        ("📈 Visual Dashboard", "Interactive charts: heatmaps, distributions, trends"),
        ("🤖 Predict Failure", "ML-based failure probability with 3 models"),
        ("📉 Growth Forecast", "Multi-year revenue growth prediction"),
        ("💡 Get Recommendations", "AI-powered suggestions to reduce risk"),
        ("🏢 Add Your Startup", "Register and track your own startup"),
    ]
    for i, (title, desc) in enumerate(features):
        with cols[i % 3]:
            st.markdown(
                f"""<div style="background:#f8f9fa;border-radius:.8rem;padding:1rem;
                    border-left:4px solid #667eea;margin-bottom:.8rem;">
                    <b>{title}</b><br/><small style="color:#666;">{desc}</small>
                </div>""",
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────
# 2. DATASET EXPLORER
# ─────────────────────────────────────────

def render_dataset_explorer():
    st.title("📊 Dataset Explorer")
    df = load_master()

    with st.expander("📂 Upload Custom Dataset (optional)", expanded=False):
        uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
        if uploaded:
            if uploaded.name.endswith(".csv"):
                df = pd.read_csv(uploaded)
            else:
                df = pd.read_excel(uploaded)
            st.success(f"Loaded {len(df)} rows from {uploaded.name}")

    # ── Filters ──
    st.sidebar.markdown("### 🔍 Filters")
    sectors = ["All"] + sorted(df["Sector"].dropna().unique().tolist())
    sel_sector = st.sidebar.selectbox("Sector", sectors)
    if sel_sector != "All":
        df = df[df["Sector"] == sel_sector]

    statuses = ["All"] + sorted(df["Startup_Status"].dropna().unique().tolist())
    sel_status = st.sidebar.selectbox("Status", statuses)
    if sel_status != "All":
        df = df[df["Startup_Status"] == sel_status]

    risk_cats = ["All"] + sorted(df["Risk_Category"].dropna().unique().tolist())
    sel_risk = st.sidebar.selectbox("Risk Category", risk_cats)
    if sel_risk != "All":
        df = df[df["Risk_Category"] == sel_risk]

    if "Total_Funding_USD_Millions" in df.columns:
        min_f = float(df["Total_Funding_USD_Millions"].min())
        max_f = float(df["Total_Funding_USD_Millions"].max())
        fund_range = st.sidebar.slider("Funding Range (USD M)", min_f, max_f, (min_f, max_f))
        df = df[df["Total_Funding_USD_Millions"].between(*fund_range)]

    st.markdown(f"**{len(df):,} records** match your filters")

    # Search
    search = st.text_input("🔎 Search startup name")
    if search:
        df = df[df["Startup_Name"].str.contains(search, case=False, na=False)]

    st.dataframe(df.reset_index(drop=True), use_container_width=True, height=400)

    # Summary statistics
    st.subheader("📐 Summary Statistics")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    st.dataframe(df[num_cols].describe().T.style.format("{:.2f}"), use_container_width=True)

    # Download
    csv = df.to_csv(index=False).encode()
    st.download_button("⬇️ Download Filtered CSV", csv, "filtered_startups.csv", "text/csv")


# ─────────────────────────────────────────
# 3. DASHBOARD
# ─────────────────────────────────────────

def render_dashboard():
    st.title("📈 Interactive Dashboard")
    df = load_master()

    tab1, tab2, tab3 = st.tabs(["📊 Overview", "🔥 Advanced Analytics", "💰 Financial Trends"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            status_counts = df["Startup_Status"].value_counts().reset_index()
            status_counts.columns = ["Status", "Count"]
            fig = px.pie(status_counts, values="Count", names="Status",
                         title="Startup Status Distribution", hole=0.35,
                         color="Status", color_discrete_map=STATUS_COLORS)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            risk_counts = df["Risk_Category"].value_counts().reset_index()
            risk_counts.columns = ["Risk", "Count"]
            fig2 = px.bar(risk_counts, x="Risk", y="Count",
                          title="Risk Category Distribution",
                          color="Risk", color_discrete_map=RISK_COLORS,
                          template="plotly_white")
            st.plotly_chart(fig2, use_container_width=True)

        top_sectors = df.groupby("Sector")["Total_Funding_USD_Millions"].sum().nlargest(10).reset_index()
        fig3 = px.bar(top_sectors, x="Total_Funding_USD_Millions", y="Sector",
                      orientation="h", title="Top 10 Sectors by Total Funding",
                      template="plotly_white", color="Total_Funding_USD_Millions",
                      color_continuous_scale="Blues")
        fig3.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig3, use_container_width=True)

        city_counts = df["City"].value_counts().nlargest(12).reset_index()
        city_counts.columns = ["City", "Count"]
        fig4 = px.bar(city_counts, x="City", y="Count",
                      title="Startup Hubs by City",
                      template="plotly_white", color="Count",
                      color_continuous_scale="Viridis")
        st.plotly_chart(fig4, use_container_width=True)

    with tab2:
        # Correlation heatmap
        num_feats = [c for c in FEAT_COLS if c in df.columns][:12]
        fig_hm = heatmap_corr(df, num_feats, "Feature Correlation Heatmap")
        st.plotly_chart(fig_hm, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_dist = px.histogram(df, x="Failure_Probability_Score",
                                    nbins=30, title="Failure Probability Distribution",
                                    color_discrete_sequence=["#667eea"],
                                    template="plotly_white")
            st.plotly_chart(fig_dist, use_container_width=True)
        with c2:
            fig_box = px.box(df, x="Risk_Category", y="Failure_Probability_Score",
                             color="Risk_Category", color_discrete_map=RISK_COLORS,
                             title="Failure Score by Risk Category",
                             template="plotly_white")
            st.plotly_chart(fig_box, use_container_width=True)

        # Sunburst
        fig_sun = px.sunburst(
            df.groupby(["Sector", "Risk_Category"])["Startup_Name"].count().reset_index(name="count"),
            path=["Sector", "Risk_Category"], values="count",
            title="Sector → Risk Category Breakdown",
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        st.plotly_chart(fig_sun, use_container_width=True)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            fig_rev = px.scatter(
                df.sample(min(1000, len(df))),
                x="Total_Funding_USD_Millions", y="Monthly_Revenue_USD_K",
                color="Risk_Category", color_discrete_map=RISK_COLORS,
                title="Funding vs Monthly Revenue", template="plotly_white",
                opacity=0.6,
            )
            st.plotly_chart(fig_rev, use_container_width=True)
        with c2:
            fig_burn = px.scatter(
                df.sample(min(1000, len(df))),
                x="Monthly_Burn_Rate_USD_K", y="Cash_Runway_Months",
                color="Startup_Status", color_discrete_map=STATUS_COLORS,
                title="Burn Rate vs Cash Runway", template="plotly_white",
                opacity=0.6,
            )
            st.plotly_chart(fig_burn, use_container_width=True)

        fig_yr = df.groupby("Founded_Year")["Startup_Name"].count().reset_index(name="Count")
        fig_yr = fig_yr[fig_yr["Founded_Year"] >= 2000]
        fig_timeline = px.area(fig_yr, x="Founded_Year", y="Count",
                               title="Startups Founded per Year",
                               template="plotly_white",
                               color_discrete_sequence=["#667eea"])
        st.plotly_chart(fig_timeline, use_container_width=True)


# ─────────────────────────────────────────
# 4. ADD STARTUP
# ─────────────────────────────────────────

def render_add_startup(user_email: str):
    st.title("🏢 Add Your Startup")
    with st.form("add_startup_form"):
        col1, col2 = st.columns(2)
        with col1:
            name       = st.text_input("Startup Name *")
            industry   = st.selectbox("Industry", [
                "Fintech","HealthTech","EdTech","E-Commerce","SaaS","AgriTech",
                "CleanTech","LogiTech","Media","AI/ML","Other"])
            funding    = st.number_input("Total Funding (USD Millions)", min_value=0.0, step=0.1)
            revenue    = st.number_input("Monthly Revenue (USD K)", min_value=0.0, step=1.0)
            employees  = st.number_input("Number of Employees", min_value=1, step=1)
        with col2:
            market     = st.slider("Market Size Score (1-10)", 1, 10, 5)
            growth     = st.number_input("Revenue Growth Rate (%)", min_value=-100.0, step=0.1)
            expenses   = st.number_input("Monthly Expenses (USD K)", min_value=0.0, step=1.0)
            location   = st.text_input("City / Location")
            logo       = st.file_uploader("Upload Logo (optional)", type=["png","jpg","jpeg"])

        submitted = st.form_submit_button("💾 Save Startup", use_container_width=True)

    if submitted:
        if not name:
            st.error("Startup name is required.")
        else:
            logo_path = ""
            if logo:
                os.makedirs("assets/logos", exist_ok=True)
                logo_path = f"assets/logos/{name.replace(' ','_')}.png"
                img = Image.open(logo)
                img.save(logo_path)

            record = {
                "name": name, "industry": industry,
                "funding_usd_m": funding, "revenue_usd_k": revenue,
                "employees": employees, "market_size_score": market,
                "growth_rate_pct": growth, "expenses_usd_k": expenses,
                "location": location, "logo_path": logo_path,
                "added_by": user_email,
            }
            save_startup(record)
            st.success(f"✅ '{name}' saved successfully!")
            st.balloons()


# ─────────────────────────────────────────
# 5. PREDICTION
# ─────────────────────────────────────────

def render_prediction():
    st.title("🤖 Startup Failure Prediction")

    df = load_master()

    # Train if needed
    if not models_trained():
        with st.spinner("Training ML models on dataset… (first run only)"):
            metrics = train_all_models(df)
            train_growth_model(df)
            st.session_state["model_metrics"] = metrics
            st.success("✅ Models trained!")

    model_choice = st.selectbox("Select Model",
                                ["Random Forest", "Logistic Regression", "KNN"])

    st.subheader("📋 Enter Startup Details")
    col1, col2, col3 = st.columns(3)

    inputs = {}
    fields = {
        "Age_of_Startup_Years":          (col1, "Age (Years)", 3, 0, 30, 1),
        "Total_Funding_USD_Millions":    (col1, "Total Funding (USD M)", 5.0, 0.0, 5000.0, 0.5),
        "No_of_Funding_Rounds":          (col1, "Funding Rounds", 2, 0, 20, 1),
        "Team_Size":                     (col2, "Team Size", 20, 1, 5000, 1),
        "Founder_Experience_Years":      (col2, "Founder Experience (Yrs)", 5, 0, 40, 1),
        "Monthly_Burn_Rate_USD_K":       (col2, "Monthly Burn (USD K)", 50.0, 0.0, 10000.0, 5.0),
        "Monthly_Revenue_USD_K":         (col3, "Monthly Revenue (USD K)", 30.0, 0.0, 100000.0, 5.0),
        "Gross_Margin_Pct":              (col3, "Gross Margin (%)", 40.0, -100.0, 100.0, 1.0),
        "Cash_Runway_Months":            (col3, "Cash Runway (Months)", 12, 0, 120, 1),
        "Market_Size_Score":             (col1, "Market Size Score (1-10)", 5, 1, 10, 1),
        "Product_Market_Fit_Score":      (col1, "PMF Score (1-10)", 5, 1, 10, 1),
        "Tech_Innovation_Score":         (col2, "Tech Innovation (1-10)", 5, 1, 10, 1),
        "Investor_Confidence_Score":     (col2, "Investor Confidence (1-10)", 5, 1, 10, 1),
        "Revenue_Growth_Rate_Pct":       (col3, "Revenue Growth Rate (%)", 10.0, -100.0, 500.0, 1.0),
        "Employee_Retention_Rate":       (col3, "Employee Retention (%)", 80.0, 0.0, 100.0, 1.0),
    }

    for key, (col, label, default, lo, hi, step) in fields.items():
        with col:
            if isinstance(default, float):
                inputs[key] = st.number_input(label, min_value=float(lo),
                                               max_value=float(hi), value=float(default), step=float(step))
            else:
                inputs[key] = st.number_input(label, min_value=int(lo),
                                               max_value=int(hi), value=int(default), step=int(step))

    if st.button("🔮 Predict Now", type="primary", use_container_width=True):
        with st.spinner("Running prediction…"):
            result = predict_failure(inputs, model_choice)

        if not result:
            st.error("Models not available. Please retrain.")
            return

        st.markdown("---")
        st.subheader("📊 Prediction Results")
        c1, c2, c3 = st.columns(3)
        c1.plotly_chart(gauge_chart(result["failure_prob"], "Failure Probability"), use_container_width=True)
        c2.plotly_chart(gauge_chart(result["success_prob"], "Success Probability"), use_container_width=True)
        c3.metric("🏷️ Risk Level", result["risk_level"])
        c3.metric("🔵 Cluster", cluster_label(result["cluster"]))

        # Feature importance
        if result.get("importances"):
            st.subheader("🔍 Feature Importance (Explainability)")
            names = list(result["importances"].keys())
            vals  = np.array(list(result["importances"].values()))
            fig = feature_importance_chart(names, vals)
            st.plotly_chart(fig, use_container_width=True)

        # Explanation text
        fp = result["failure_prob"]
        if fp < 35:
            msg = "✅ **Low Risk** – Your startup shows strong fundamentals. Keep focusing on growth."
        elif fp < 65:
            msg = "⚠️ **Medium Risk** – Some indicators need attention. Review burn rate and PMF."
        else:
            msg = "🚨 **High Risk** – Immediate action needed on funding, retention, and burn control."
        st.info(msg)

    # Show model metrics if available
    if st.session_state.get("model_metrics"):
        with st.expander("📐 Model Evaluation Metrics"):
            metrics = st.session_state["model_metrics"]
            rows = []
            for mname, mvals in metrics.items():
                if "accuracy" in mvals:
                    rows.append({"Model": mname,
                                 "Accuracy (%)": mvals["accuracy"],
                                 "ROC-AUC (%)": mvals["roc_auc"]})
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ─────────────────────────────────────────
# 6. GROWTH PREDICTION
# ─────────────────────────────────────────

def render_growth_prediction():
    st.title("📉 Growth Prediction")
    st.markdown("Uses **Multi-Linear Regression** to project revenue growth rate over future years.")

    df = load_master()
    if not models_trained():
        with st.spinner("Training growth model…"):
            train_all_models(df)
            train_growth_model(df)

    col1, col2, col3, col4 = st.columns(4)
    current_age  = col1.number_input("Current Startup Age (Years)", 1, 20, 3)
    funding      = col2.number_input("Total Funding (USD M)", 0.0, 5000.0, 5.0, step=0.5)
    team_size    = col3.number_input("Team Size", 1, 5000, 20)
    years_ahead  = col4.slider("Forecast Horizon (Years)", 1, 10, 5)

    if st.button("📈 Generate Growth Forecast", type="primary"):
        forecast_df = predict_growth(current_age, funding, team_size, years_ahead)
        if forecast_df.empty:
            st.error("Growth model not available.")
            return

        st.subheader("📊 Predicted Revenue Growth Rate")
        st.dataframe(forecast_df, use_container_width=True)

        fig = px.line(forecast_df, x="Year", y="Predicted_Growth_Rate_Pct",
                      title="Revenue Growth Rate Forecast",
                      markers=True, template="plotly_white",
                      color_discrete_sequence=["#667eea"])
        fig.add_hline(y=0, line_dash="dash", line_color="red",
                      annotation_text="Break-even")
        fig.update_layout(yaxis_title="Growth Rate (%)")
        st.plotly_chart(fig, use_container_width=True)

        avg = forecast_df["Predicted_Growth_Rate_Pct"].mean()
        if avg > 15:
            st.success(f"🚀 Strong average growth of **{avg:.1f}%** projected!")
        elif avg > 0:
            st.warning(f"📊 Moderate average growth of **{avg:.1f}%** projected.")
        else:
            st.error(f"⚠️ Negative average growth of **{avg:.1f}%** projected. Review strategy.")


# ─────────────────────────────────────────
# 7. RECOMMENDATIONS
# ─────────────────────────────────────────

def render_recommendations():
    st.title("💡 Recommendations Engine")
    st.markdown("Get personalized, AI-assisted improvement suggestions.")

    col1, col2 = st.columns(2)
    with col1:
        burn_rate   = st.number_input("Monthly Burn Rate (USD K)", 0.0, 50000.0, 100.0)
        revenue     = st.number_input("Monthly Revenue (USD K)", 0.0, 100000.0, 50.0)
        runway      = st.number_input("Cash Runway (Months)", 0, 120, 6)
        funding     = st.number_input("Total Funding (USD M)", 0.0, 5000.0, 2.0)
    with col2:
        pmf_score   = st.slider("Product-Market Fit Score (1-10)", 1, 10, 5)
        retention   = st.slider("Employee Retention Rate (%)", 0, 100, 70)
        cac_ltv     = st.number_input("CAC-to-LTV Ratio", 0.0, 10.0, 1.5)
        growth_rate = st.number_input("Revenue Growth Rate (%)", -100.0, 500.0, 5.0)

    if st.button("🔮 Generate Recommendations", type="primary"):
        recs = []

        # Rule-based
        if runway < 6:
            recs.append(("🚨 Critical", "Cash Runway < 6 months",
                          "Immediately cut non-essential expenses and seek bridge funding."))
        if burn_rate > revenue * 2:
            recs.append(("⚠️ High", "Burn Rate > 2× Revenue",
                          "Reduce monthly burn by 30–40% through team optimization and vendor renegotiation."))
        if pmf_score < 5:
            recs.append(("⚠️ High", "Low Product-Market Fit",
                          "Run customer discovery interviews. Consider pivoting core feature set."))
        if retention < 60:
            recs.append(("⚠️ Medium", "Low Employee Retention",
                          "Introduce equity plans, flexible work policies, and growth paths."))
        if cac_ltv > 1.0:
            recs.append(("⚠️ Medium", "CAC > LTV",
                          "Improve onboarding to increase LTV. Optimize acquisition channels."))
        if growth_rate < 5:
            recs.append(("💡 Low", "Slow Revenue Growth",
                          "Expand to adjacent markets. Introduce upsell/cross-sell strategies."))
        if funding < 1:
            recs.append(("💡 Low", "Low Funding",
                          "Prepare pitch deck and approach Seed/Series-A VCs or angel networks."))
        if not recs:
            recs.append(("✅ Good", "Metrics Look Healthy",
                          "Keep monitoring KPIs. Consider expanding team and market reach."))

        for severity, issue, suggestion in recs:
            color = {"🚨 Critical": "#fadbd8", "⚠️ High": "#fef9e7",
                     "⚠️ Medium": "#eaf4fb", "💡 Low": "#eafaf1",
                     "✅ Good": "#d5f5e3"}.get(severity, "#f8f9fa")
            st.markdown(
                f"""<div style="background:{color};border-radius:.8rem;
                    padding:1rem;margin-bottom:.8rem;">
                    <b>{severity} — {issue}</b><br/>
                    <span style="color:#444;">{suggestion}</span>
                </div>""",
                unsafe_allow_html=True,
            )
