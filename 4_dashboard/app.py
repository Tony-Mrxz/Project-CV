"""
Campus Vision AI - Surveillance Operations Console
Main Streamlit Application
Footfall Density & Congestion Heatmapping
"""

import os
import sys
import datetime
import streamlit as st
import pandas as pd

# Add project root directory to sys.path to enable smooth module resolution
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Set Matplotlib cache dir to local writable folder
os.environ["MPLCONFIGDIR"] = os.path.join(ROOT_DIR, "data", ".mpl_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

# Page Configuration
st.set_page_config(
    page_title="Campus Vision AI | Operator Console",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Dark Theme CSS for Modern Surveillance Control Room Aesthetic
st.markdown(
    """
    <style>
    /* Dark Surveillance Background */
    .stApp {
        background-color: #0e1117;
        color: #c9d1d9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }

    /* Subtle Borders & Section Card Wrappers */
    div[data-testid="stVerticalBlock"] > div {
        border-color: #30363d;
    }

    /* Custom Metric Styling */
    div[data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #8b949e !important;
        font-size: 0.8rem !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    div[data-testid="stMetricValue"] {
        color: #00e5ff !important;
        font-family: monospace;
    }

    /* Primary Accent Buttons */
    .stButton>button {
        background-color: #161b22;
        color: #58a6ff;
        border: 1px solid #30363d;
        border-radius: 6px;
        font-size: 0.82rem;
        transition: all 0.2s ease;
    }

    .stButton>button:hover {
        background-color: #21262d;
        border-color: #58a6ff;
        color: #ffffff;
    }

    /* Form Submit Button */
    div[data-testid="stFormSubmitButton"]>button {
        background-color: #1f6feb;
        color: #ffffff;
        border: 1px solid #388bfd;
        font-weight: 600;
    }

    div[data-testid="stFormSubmitButton"]>button:hover {
        background-color: #388bfd;
        border-color: #58a6ff;
    }

    /* Sidebar Aesthetic */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }

    /* Streamlit Alert Boxes */
    div[data-testid="stAlert"] {
        background-color: #161b22;
        border: 1px solid #30363d;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Imports after sys.path setup
from utils.database import init_db, seed_synthetic_data, DEFAULT_DB_PATH
from utils.analytics import (
    fetch_detections_dataframe,
    calculate_kpis,
    get_zone_configurations
)
from components.sidebar import render_sidebar
from components.kpi_cards import render_kpi_cards
from components.cctv_viewer import render_cctv_viewer
from components.heatmap import render_congestion_heatmap
from components.zone_chart import render_zone_congestion_analysis
from components.query_panel import render_query_panel

# Database Initialization & Fallback
try:
    init_db()
    # Check if database has records, auto-seed if empty for instant out-of-the-box demo
    seed_synthetic_data(force=False)
except Exception as e:
    st.error(f"Database initialization warning: {e}")

# Main Application Layout
def main():
    # 1. Sidebar Controls
    controls = render_sidebar()
    active_cam = controls["camera_id"]
    time_range = controls["time_range"]
    mode = controls["mode"]
    colormap = controls["colormap"]
    prov_filter = controls.get("provenance_filter", "ALL")

    # 2. Main Dashboard Header
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: flex-start; padding-bottom: 12px; margin-bottom: 16px; border-bottom: 1px solid #30363d;">
            <div>
                <div style="display: flex; align-items: center; gap: 12px;">
                    <span style="font-size: 1.85rem; font-weight: 800; color: #ffffff; letter-spacing: -0.5px;">
                        CAMPUS VISION AI
                    </span>
                    <span style="background: #122822; border: 1px solid #00e676; border-radius: 4px; padding: 3px 10px; font-size: 0.72rem; color: #00e676; font-family: monospace; font-weight: 600;">
                        ● SURVEILLANCE ONLINE
                    </span>
                    <span style="background: #1c2738; border: 1px solid #388bfd; border-radius: 4px; padding: 3px 10px; font-size: 0.72rem; color: #58a6ff; font-family: monospace;">
                        FOOTFALL & CONGESTION HEATMAP
                    </span>
                </div>
                <div style="font-size: 0.85rem; color: #8b949e; margin-top: 4px;">
                    Real-Time Computer Vision Analytics, Spatial Homography Density Mapping & Natural Language Surveillance RAG
                </div>
            </div>
            <div style="text-align: right; font-family: monospace; font-size: 0.75rem; color: #8b949e;">
                <div>SYSTEM TIME: <span style="color: #00e5ff;">13:30:00 UTC</span></div>
                <div>FRAME RATE: <span style="color: #00e676;">29.97 FPS (SYNCHRONIZED)</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 3. Data Querying based on Active Scope
    min_t, max_t = time_range
    df_filtered = fetch_detections_dataframe(
        camera_id=active_cam,
        min_ts=min_t,
        max_ts=max_t,
        provenance_filter=prov_filter
    )

    zones_cfg = get_zone_configurations()

    # 4. Top KPI Cards Row
    kpis = calculate_kpis(df_filtered, zones_cfg)
    render_kpi_cards(kpis)

    st.markdown("<div style='margin-bottom: 20px;'></div>", unsafe_allow_html=True)

    # 5. Main Split-Screen Visualization
    # Left: CCTV Frame Preview | Right: 2D Floorplan Congestion Heatmap
    col_left, col_right = st.columns([1, 1], gap="medium")

    with col_left:
        render_cctv_viewer(
            camera_id=active_cam,
            df_filtered=df_filtered,
            mode=mode
        )

    with col_right:
        render_congestion_heatmap(
            df_filtered=df_filtered,
            colormap=colormap,
            zones_cfg=zones_cfg
        )

    # 6. Zone-wise Congestion Analysis
    render_zone_congestion_analysis(df_filtered=df_filtered)

    # 7. Grounded Natural-Language Query Panel & Evidence Gallery
    render_query_panel(
        camera_id=active_cam,
        time_range=time_range
    )

    # 8. Hackathon Operator Footer
    st.markdown(
        """
        <div style="border-top: 1px solid #30363d; margin-top: 40px; padding: 20px 0; font-size: 0.75rem; color: #8b949e; display: flex; justify-content: space-between; align-items: center;">
            <div>
                <strong>Campus Vision AI</strong> | College Hackathon Demonstration Edition | Model: YOLOv8-X + DeepSORT + Spatial Homography
            </div>
            <div style="font-family: monospace;">
                DATABASE: SQLite3 (WAL Mode) | ARCHITECTURE: Modular Decoupled Streamlit + RAG
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
