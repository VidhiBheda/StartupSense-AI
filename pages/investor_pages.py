"""
pages/investor_pages.py - All Investor tab renderers
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

from database import load_master, load_startups
from models.ml_models import (
    train_all_models, predict_failure, models_trained,
    train_growth_model, predict_growth, cluster_label,
)
from utils.helpers import (
    bar_chart, pie_chart, gauge_chart, heatmap_corr,
    feature_importance_chart, RISK_COLORS, STATUS_COLORS, FEATURE_COLS,
)


# ─────────────────────────────────────────
# 1. HOME
# ─────────────────────────────────────────

def render_investor_home():
    st.title("🏠 Investor Intelligence Hub")
    st.markdown("""
    <div style="background:linear-gradient(135deg,#11998e20,#38ef7d20);
        border-radius:1rem;padding:1.5rem;margin-bottom:1rem;">
        <h3>Make Data-Driven Investment Decisions</h3>
        <p style="color:#555;">
        Analyse India's startup ecosystem, compare ventures side-by-side,
        evaluate risk scores, and get AI-powered investment insights — all in one place.
        </p>
    </div>
    """, unsafe_allow_html=True)

    df = load_master()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🏢 Total Startups", f"{len(df):,}")
    c2.metric("💰 Avg Funding (USD M)", f"{df['Total_Funding_USD_Millions'].mean():.1f}")
    c3.metric("📈 Avg Growth Rate (%)", f"{df['Revenue_Growth_Rate_Pct'].mean():.1f}")
    c4.metric("⚠️ High Risk", f"{(df['Risk_Category']=='High').sum():,}")

    # Top sectors by funding
    top = df.groupby("Sector")["Total_Funding_USD_Millions"].sum().nlargest(8).reset_index()
    fig = bar_chart(top, "Sector", "Total_Funding_USD_Millions", "Top Sectors by Total Funding")
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────
# 2. ALL STARTUPS
# ─────────────────────────────────────────

def render_all_startups():
    st.title("📂 All Startups")
    df = load_master()
    user_db = load_startups()

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        sectors = ["All"] + sorted(df["Sector"].dropna().unique().tolist())
        sel = st.selectbox("Sector", sectors)
    with col2:
        risks = ["All", "Low", "Medium", "High"]
        sel_risk = st.selectbox("Risk", risks)
    with col3:
        search = st.text_input("Search by name")

    view = df.copy()
    if sel != "All":
        view = view[view["Sector"] == sel]
    if sel_risk != "All":
        view = view[view["Risk_Category"] == sel_risk]
    if search:
        view = view[view["Startup_Name"].str.contains(search, case=False, na=False)]

    st.markdown(f"**{len(view):,} startups**")

    # Card grid
    for i in range(0, min(30, len(view)), 3):
        cols = st.columns(3)
        for j, col in enumerate(cols):
            if i + j < len(view):
                row = view.iloc[i + j]
                risk_color = RISK_COLORS.get(row.get("Risk_Category", "Low"), "#999")
                status_color = STATUS_COLORS.get(row.get("Startup_Status", "Active"), "#999")
                with col:
                    st.markdown(
                        f"""
                        <div style="background:#f8f9fa;border-radius:.8rem;
                            padding:1rem;border-top:4px solid {risk_color};
                            margin-bottom:.8rem;min-height:180px;">
                            <b style="font-size:1rem;">{row['Startup_Name']}</b><br/>
                            <span style="color:#666;font-size:.85rem;">
                                {row.get('Sector','—')} · {row.get('City','—')}</span><br/><br/>
                            <span style="background:{risk_color};color:white;
                                padding:2px 8px;border-radius:999px;font-size:.75rem;">
                                {row.get('Risk_Category','—')}</span>
                            <span style="background:{status_color};color:white;
                                padding:2px 8px;border-radius:999px;font-size:.75rem;margin-left:4px;">
                                {row.get('Startup_Status','—')}</span><br/><br/>
                            <small>💰 ${row.get('Total_Funding_USD_Millions',0):.1f}M &nbsp;|&nbsp;
                            👥 {int(row.get('Team_Size',0))} &nbsp;|&nbsp;
                            📊 {row.get('Failure_Probability_Score',0):.1f}% risk</small>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    # Also show user-added startups
    if not user_db.empty:
        st.subheader("🆕 User-Added Startups")
        st.dataframe(user_db, use_container_width=True)


# ─────────────────────────────────────────
# 3. STARTUP ANALYSIS
# ─────────────────────────────────────────

def render_startup_analysis():
    st.title("📊 Startup Analysis")
    df = load_master()

    selected = st.selectbox("Select Startup", df["Startup_Name"].tolist())
    row = df[df["Startup_Name"] == selected].iloc[0]

    # Ensure models
    if not models_trained():
        with st.spinner("Training models…"):
            train_all_models(df)
            train_growth_model(df)

    col1, col2 = st.columns([1, 2])
    with col1:
        risk_color = RISK_COLORS.get(row.get("Risk_Category", "Low"), "#999")
        st.markdown(
            f"""
            <div style="background:#f8f9fa;border-radius:1rem;padding:1.5rem;
                border-left:6px solid {risk_color};">
                <h3>{row['Startup_Name']}</h3>
                <p><b>Sector:</b> {row.get('Sector','—')}</p>
                <p><b>City:</b> {row.get('City','—')}</p>
                <p><b>Status:</b> {row.get('Startup_Status','—')}</p>
                <p><b>Risk:</b> {row.get('Risk_Category','—')}</p>
                <p><b>Funding:</b> ${row.get('Total_Funding_USD_Millions',0):.1f}M</p>
                <p><b>Team Size:</b> {int(row.get('Team_Size',0))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        # Radar chart
        categories = ["Market_Size_Score", "Product_Market_Fit_Score",
                      "Tech_Innovation_Score", "Operational_Efficiency_Score",
                      "Investor_Confidence_Score"]
        vals = [row.get(c, 5) for c in categories]
        labels = [c.replace("_Score","").replace("_"," ") for c in categories]

        fig = go.Figure(go.Scatterpolar(
            r=vals + [vals[0]], theta=labels + [labels[0]],
            fill="toself", fillcolor="rgba(102,126,234,0.3)",
            line_color="#667eea",
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(range=[0, 10])),
            title=f"{selected} – Score Radar",
            template="plotly_white", height=350,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Prediction
    st.subheader("🤖 ML Prediction")
    feat_dict = {c: row.get(c, 0) for c in FEATURE_COLS if c in row}
    result = predict_failure(feat_dict, "Random Forest")

    if result:
        c1, c2, c3 = st.columns(3)
        c1.plotly_chart(gauge_chart(result["failure_prob"], "Failure Prob %"), use_container_width=True)
        c2.plotly_chart(gauge_chart(result["success_prob"], "Success Prob %"), use_container_width=True)
        c3.metric("Risk Level", result["risk_level"])
        c3.metric("Cluster", cluster_label(result["cluster"]))

    # 3-Year projection
    st.subheader("📈 3-Year Growth Projection")
    forecast = predict_growth(
        int(row.get("Age_of_Startup_Years", 3)),
        float(row.get("Total_Funding_USD_Millions", 5)),
        int(row.get("Team_Size", 20)),
        3,
    )
    if not forecast.empty:
        fig_f = px.bar(forecast, x="Year", y="Predicted_Growth_Rate_Pct",
                       title="Projected Revenue Growth Rate",
                       template="plotly_white",
                       color="Predicted_Growth_Rate_Pct",
                       color_continuous_scale="RdYlGn")
        st.plotly_chart(fig_f, use_container_width=True)

    # Investment insight
    st.subheader("💼 Investment Insight")
    fp = result.get("failure_prob", 50) if result else 50
    if fp < 30:
        st.success(f"✅ **Strong Investment Candidate** – Failure probability is only {fp}%. Consider funding.")
    elif fp < 60:
        st.warning(f"⚠️ **Moderate Risk** – {fp}% failure probability. Due diligence recommended before investing.")
    else:
        st.error(f"🚨 **High Risk Investment** – {fp}% failure probability. Avoid or wait for turnaround signals.")


# ─────────────────────────────────────────
# 4. COMPARISON
# ─────────────────────────────────────────

def render_comparison():
    st.title("⚖️ Startup Comparison")
    df = load_master()
    names = df["Startup_Name"].tolist()

    selected = st.multiselect("Select 2–5 Startups to Compare", names,
                               default=names[:3])

    if len(selected) < 2:
        st.info("Select at least 2 startups.")
        return

    subset = df[df["Startup_Name"].isin(selected)]

    metrics = ["Total_Funding_USD_Millions", "Monthly_Revenue_USD_K",
               "Revenue_Growth_Rate_Pct", "Failure_Probability_Score",
               "Team_Size", "Cash_Runway_Months"]

    # Side-by-side metric table
    st.subheader("📐 Key Metrics Comparison")
    compare_df = subset[["Startup_Name"] + [m for m in metrics if m in subset.columns]].set_index("Startup_Name")
    st.dataframe(compare_df.style.format("{:.2f}"), use_container_width=True)

    # Bar charts
    for metric in ["Total_Funding_USD_Millions", "Failure_Probability_Score", "Revenue_Growth_Rate_Pct"]:
        if metric in subset.columns:
            fig = px.bar(subset, x="Startup_Name", y=metric,
                         title=metric.replace("_", " "),
                         color="Startup_Name", template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

    # Radar comparison
    st.subheader("🕸️ Score Radar Comparison")
    score_cols = ["Market_Size_Score", "Product_Market_Fit_Score",
                  "Tech_Innovation_Score", "Operational_Efficiency_Score",
                  "Investor_Confidence_Score"]
    labels = [c.replace("_Score","").replace("_"," ") for c in score_cols]

    fig_radar = go.Figure()
    for _, row in subset.iterrows():
        vals = [row.get(c, 5) for c in score_cols]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=labels + [labels[0]],
            fill="toself", name=row["Startup_Name"],
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(range=[0, 10])),
        title="Score Radar Comparison", template="plotly_white",
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ─────────────────────────────────────────
# 5. AI CHATBOT
# ─────────────────────────────────────────

def render_chatbot():
    st.title("🤖 AI Investment Chatbot")
    st.markdown("Ask about any startup by name or pose investment questions.")

    df = load_master()

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {"role": "assistant", "content":
             "👋 Hello! I'm your AI Investment Assistant. Ask me about any startup in the dataset (e.g. *Tell me about Flipkart*) or type a question."}
        ]

    # Display chat
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask about a startup or investment…")

    if user_input:
        st.session_state["chat_history"].append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        response = _chatbot_logic(user_input, df)
        st.session_state["chat_history"].append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)


def _chatbot_logic(query: str, df: pd.DataFrame) -> str:
    q = query.lower()

    # Check if startup name in query
    for name in df["Startup_Name"].tolist():
        if name.lower() in q:
            row = df[df["Startup_Name"] == name].iloc[0]
            if not models_trained():
                train_all_models(df)
                train_growth_model(df)
            feat_dict = {c: row.get(c, 0) for c in FEATURE_COLS if c in row}
            result = predict_failure(feat_dict, "Random Forest")
            fp = result.get("failure_prob", "N/A") if result else "N/A"
            invest = ("✅ Strong Buy" if isinstance(fp, float) and fp < 30
                      else "⚠️ Moderate" if isinstance(fp, float) and fp < 60
                      else "🚨 Risky")
            return (
                f"### 📊 {name}\n"
                f"- **Sector:** {row.get('Sector','—')}\n"
                f"- **City:** {row.get('City','—')}\n"
                f"- **Status:** {row.get('Startup_Status','—')}\n"
                f"- **Funding:** ${row.get('Total_Funding_USD_Millions',0):.1f}M\n"
                f"- **Team:** {int(row.get('Team_Size',0))} people\n"
                f"- **Risk Category:** {row.get('Risk_Category','—')}\n"
                f"- **Failure Probability (ML):** {fp}%\n"
                f"- **Investment Signal:** {invest}\n\n"
                f"*Use the Startup Analysis tab for a full deep-dive.*"
            )

    # Generic questions
    if "high risk" in q or "riskiest" in q:
        top5 = df.nlargest(5, "Failure_Probability_Score")[["Startup_Name","Failure_Probability_Score","Sector"]]
        resp = "### 🚨 Top 5 Highest Risk Startups\n"
        for _, r in top5.iterrows():
            resp += f"- **{r['Startup_Name']}** ({r['Sector']}) – {r['Failure_Probability_Score']:.1f}%\n"
        return resp

    if "best" in q or "safest" in q or "low risk" in q:
        top5 = df.nsmallest(5, "Failure_Probability_Score")[["Startup_Name","Failure_Probability_Score","Sector"]]
        resp = "### ✅ Top 5 Lowest Risk Startups\n"
        for _, r in top5.iterrows():
            resp += f"- **{r['Startup_Name']}** ({r['Sector']}) – {r['Failure_Probability_Score']:.1f}%\n"
        return resp

    if "sector" in q or "industry" in q:
        sector_risk = df.groupby("Sector")["Failure_Probability_Score"].mean().sort_values()
        resp = "### 📊 Average Risk Score by Sector (lowest first)\n"
        for sector, score in sector_risk.head(8).items():
            resp += f"- **{sector}:** {score:.1f}%\n"
        return resp

    if "how many" in q and "active" in q:
        n = (df["Startup_Status"] == "Active").sum()
        return f"There are **{n:,}** active startups in the dataset."

    if "help" in q or "what can" in q:
        return (
            "I can help you with:\n"
            "- **Startup lookup** – Ask *Tell me about Ola* or *Zomato analysis*\n"
            "- **Risk queries** – Ask *Which startups are high risk?*\n"
            "- **Sector analysis** – Ask *Which sector has lowest risk?*\n"
            "- **Best bets** – Ask *What are the safest startups?*\n"
        )

    return (
        "I didn't find a specific match. Try asking:\n"
        "- *Tell me about [Startup Name]*\n"
        "- *Which startups are high risk?*\n"
        "- *Which sector has lowest risk?*"
    )
