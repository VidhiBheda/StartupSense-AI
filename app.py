"""
app.py - StartupSense AI  ·  Main Entry Point
=========================================================
Intelligent Decision-Support System for Startup Failure
Prediction and Risk Evaluation (India Startup Dataset)

Run:   streamlit run app.py
"""

import streamlit as st
from streamlit_option_menu import option_menu

# ── local modules ──────────────────────────────────────
import auth
from pages.owner_pages import (
    render_home,
    render_dataset_explorer,
    render_dashboard,
    render_add_startup,
    render_prediction,
    render_growth_prediction,
    render_recommendations,
)
from pages.investor_pages import (
    render_investor_home,
    render_all_startups,
    render_startup_analysis,
    render_comparison,
    render_chatbot,
)

# ─────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────
st.set_page_config(
    page_title="StartupSense AI",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# Global CSS
# ─────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── General ── */
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Sidebar ── */
    section[data-testid="stSidebar"] { background:#1a1a2e; }
    section[data-testid="stSidebar"] * { color: #eee !important; }

    /* ── Metric cards ── */
    [data-testid="metric-container"] {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: .8rem;
        padding: .8rem 1rem;
    }

    /* ── Buttons ── */
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        transition: all .2s;
    }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 4px 12px #0002; }

    /* ── Hide default Streamlit chrome ── */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────
# Auth gate
# ─────────────────────────────────────────
if not auth.is_logged_in():
    auth.login_page()
    st.stop()

# ─────────────────────────────────────────
# Sidebar brand + user info
# ─────────────────────────────────────────
user  = auth.current_user()
role  = user.get("role", "")
name  = user.get("name", "User")

with st.sidebar:
    st.markdown(
        f"""
        <div style="text-align:center;padding:1rem 0;">
            <div style="font-size:2.5rem;">🚀</div>
            <h2 style="margin:0;font-size:1.2rem;font-weight:800;">StartupSense AI</h2>
            <p style="font-size:.8rem;color:#aaa;">Powered by ML</p>
            <hr style="border-color:#333;"/>
            <p style="font-size:.85rem;">👋 {name}</p>
            <span style="background:#667eea;color:white;padding:3px 10px;
                border-radius:999px;font-size:.75rem;">{role}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Navigation menus ──────────────────
    if role == "Startup Owner":
        selected = option_menu(
            menu_title="Navigation",
            options=[
                "Home", "Dataset Explorer", "Dashboard",
                "Add Startup", "Prediction", "Growth Prediction",
                "Recommendations", "Profile & Settings",
            ],
            icons=[
                "house-fill", "table", "bar-chart-fill",
                "building", "robot", "graph-up-arrow",
                "lightbulb-fill", "gear-fill",
            ],
            menu_icon="cast",
            default_index=0,
            styles={
                "container":     {"padding": "0", "background": "transparent"},
                "icon":          {"color": "#a0aec0", "font-size": "15px"},
                "nav-link":      {"font-size": "13px", "text-align": "left",
                                  "margin": "2px 0", "color": "#ccc"},
                "nav-link-selected": {"background": "#667eea", "color": "white",
                                      "border-radius": "8px"},
            },
        )
    else:  # Investor
        selected = option_menu(
            menu_title="Navigation",
            options=[
                "Home", "All Startups", "Startup Analysis",
                "Comparison", "AI Chatbot", "Profile & Settings",
            ],
            icons=[
                "house-fill", "grid-fill", "search",
                "bar-chart-line-fill", "robot", "gear-fill",
            ],
            menu_icon="cast",
            default_index=0,
            styles={
                "container":     {"padding": "0", "background": "transparent"},
                "icon":          {"color": "#a0aec0", "font-size": "15px"},
                "nav-link":      {"font-size": "13px", "text-align": "left",
                                  "margin": "2px 0", "color": "#ccc"},
                "nav-link-selected": {"background": "#11998e", "color": "white",
                                      "border-radius": "8px"},
            },
        )


# ─────────────────────────────────────────
# Route to the correct page
# ─────────────────────────────────────────

# ── Startup Owner routes ──────────────────────
if role == "Startup Owner":
    if selected == "Home":
        render_home()
    elif selected == "Dataset Explorer":
        render_dataset_explorer()
    elif selected == "Dashboard":
        render_dashboard()
    elif selected == "Add Startup":
        render_add_startup(user.get("email", ""))
    elif selected == "Prediction":
        render_prediction()
    elif selected == "Growth Prediction":
        render_growth_prediction()
    elif selected == "Recommendations":
        render_recommendations()
    elif selected == "Profile & Settings":
        auth.profile_settings_page()

# ── Investor routes ───────────────────────────
else:
    if selected == "Home":
        render_investor_home()
    elif selected == "All Startups":
        render_all_startups()
    elif selected == "Startup Analysis":
        render_startup_analysis()
    elif selected == "Comparison":
        render_comparison()
    elif selected == "AI Chatbot":
        render_chatbot()
    elif selected == "Profile & Settings":
        auth.profile_settings_page()
