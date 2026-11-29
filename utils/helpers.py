"""
utils/helpers.py - Shared utility functions
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────── Color palette ───────────
PALETTE = px.colors.qualitative.Vivid
RISK_COLORS = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
STATUS_COLORS = {
    "Active": "#2ecc71",
    "Failed": "#e74c3c",
    "Struggling": "#f39c12",
    "Acquired": "#3498db",
}

# ─────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────

FEATURE_COLS = [
    "Age_of_Startup_Years", "Total_Funding_USD_Millions", "No_of_Funding_Rounds",
    "Team_Size", "Founder_Experience_Years", "No_of_Founders",
    "Monthly_Burn_Rate_USD_K", "Monthly_Revenue_USD_K", "Gross_Margin_Pct",
    "CAC_to_LTV_Ratio", "Market_Size_Score", "Product_Market_Fit_Score",
    "Tech_Innovation_Score", "Operational_Efficiency_Score",
    "Investor_Confidence_Score", "Regulatory_Risk_Score",
    "Competition_Intensity_Score", "Cash_Runway_Months",
    "Employee_Retention_Rate", "User_Growth_Rate_Monthly_Pct",
    "Revenue_Growth_Rate_Pct", "Debt_to_Equity_Ratio",
    "Pivots_Count", "Patents_Filed", "Awards_Recognition",
]

TARGET_COL = "Startup_Status"


def prepare_features(df: pd.DataFrame):
    """Return X (features) and y (binary: 1=Failed/Struggling, 0=Active/Acquired)."""
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].fillna(df[available].median(numeric_only=True))
    y = df[TARGET_COL].map(
        {"Active": 0, "Acquired": 0, "Failed": 1, "Struggling": 1}
    ).fillna(0).astype(int)
    return X, y, available


def risk_badge(risk: str) -> str:
    color = RISK_COLORS.get(risk, "#999")
    return (
        f'<span style="background:{color};color:white;padding:3px 10px;'
        f'border-radius:999px;font-size:.8rem;font-weight:600;">{risk}</span>'
    )


def format_currency(value, unit="M"):
    if unit == "M":
        return f"${value:.2f}M"
    return f"${value:.1f}K"


# ─────────────────────────────────────────
# Standard charts
# ─────────────────────────────────────────

def bar_chart(df, x, y, title, color=None, color_map=None):
    fig = px.bar(
        df, x=x, y=y, title=title, color=color,
        color_discrete_map=color_map, template="plotly_white",
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(margin=dict(t=50, b=20))
    return fig


def line_chart(df, x, y, title, color=None):
    fig = px.line(
        df, x=x, y=y, title=title, color=color,
        template="plotly_white", markers=True,
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(margin=dict(t=50, b=20))
    return fig


def pie_chart(values, names, title):
    fig = px.pie(
        values=values, names=names, title=title,
        template="plotly_white", hole=0.35,
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(margin=dict(t=50, b=20))
    return fig


def heatmap_corr(df: pd.DataFrame, cols: list, title="Correlation Heatmap"):
    corr = df[cols].corr().round(2)
    fig = go.Figure(
        go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,
            colorscale="RdYlGn", zmin=-1, zmax=1,
            text=corr.values, texttemplate="%{text}",
        )
    )
    fig.update_layout(title=title, template="plotly_white",
                      height=500, margin=dict(t=50, b=20))
    return fig


def feature_importance_chart(feature_names, importances, title="Feature Importance"):
    idx = np.argsort(importances)[::-1][:15]
    fig = px.bar(
        x=importances[idx], y=[feature_names[i] for i in idx],
        orientation="h", title=title,
        labels={"x": "Importance", "y": "Feature"},
        template="plotly_white",
        color=importances[idx],
        color_continuous_scale="Blues",
    )
    fig.update_layout(yaxis=dict(autorange="reversed"),
                      margin=dict(t=50, b=20), showlegend=False)
    return fig


def gauge_chart(value: float, title: str):
    color = "#2ecc71" if value < 40 else "#f39c12" if value < 70 else "#e74c3c"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=value,
            title={"text": title, "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40], "color": "#d5f5e3"},
                    {"range": [40, 70], "color": "#fef9e7"},
                    {"range": [70, 100], "color": "#fadbd8"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 3},
                    "thickness": 0.75,
                    "value": 70,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(t=30, b=10))
    return fig
