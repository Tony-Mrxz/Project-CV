"""
4_dashboard/app.py
------------------
Campus Vision AI - Surveillance Operations Console (Schema A).
"""

import os
import sys

import streamlit as st

# Ensure project root is on sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Local writable Matplotlib cache
os.environ["MPLCONFIGDIR"] = os.path.join(ROOT_DIR, "data", ".mpl_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

st.set_page_config(
    page_title="Campus Vision AI | Operator Console",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
        color: #c9d1d9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    div[data-testid="stVerticalBlock"] > div { border-color: #30363d; }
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
    .stButton>button {
        background-color: #161b22;
        color: #58a6ff;
        border: 1px solid #30363d;
        border-radius: 6px;
        font-size: 0.82rem;
    }
    .stButton>button:hover {
        background-color: #21262d;
        border-color: #58a6ff;
        color: #ffffff;
    }
    div[data-testid="stFormSubmitButton"]>button {
        background-color: #1f6feb;
        color: #ffffff;
        border: 1px solid #388bfd;
        font-weight: 600;
    }
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

from utils.analytics import (  # noqa: E402
    calculate_kpis,
    fetch_detections_dataframe,
    fetch_zone_metrics_dataframe,
    get_zone_configurations,
)
from utils.database import init_db  # noqa: E402
from components.cctv_viewer import render_cctv_viewer  # noqa: E402
from components.heatmap import render_congestion_heatmap  # noqa: E402
from components.kpi_cards import render_kpi_cards  # noqa: E402
from components.query_panel import render_query_panel  # noqa: E402
from components.sidebar import render_sidebar  # noqa: E402
from components.zone_chart import render_zone_congestion_analysis  # noqa: E402

# Ensure Schema-A tables exist without overwriting any existing detections
try:
    init_db()
except Exception as exc:
    st.error(f"Database initialization warning: {exc}")


def main() -> None:
    controls = render_sidebar()
    active_cam = controls["camera_id"]
    time_range = controls["time_range"]
    mode = controls["mode"]
    colormap = controls["colormap"]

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
                    LAB-CLAHE Ingestion, Pose-Based Occlusion Grounding, Metric Homography & Ollama Text-to-SQL RAG
                </div>
            </div>
            <div style="text-align: right; font-family: monospace; font-size: 0.75rem; color: #8b949e;">
                <div>MODE: <span style="color: #00e5ff;">"""
        + mode.upper()
        + """</span></div>
                <div>SCHEMA: <span style="color: #00e676;">SQLite3 WAL (Schema A)</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    min_t, max_t = time_range
    df_filtered = fetch_detections_dataframe(
        camera_id=active_cam,
        min_ts=min_t,
        max_ts=max_t,
    )
    df_zone_metrics = fetch_zone_metrics_dataframe(
        camera_id=active_cam,
        min_ts=min_t,
        max_ts=max_t,
    )
    zones_cfg = get_zone_configurations()

    kpis = calculate_kpis(
        df_filtered,
        zones_config_df=zones_cfg,
        df_zone_metrics=df_zone_metrics,
    )
    render_kpi_cards(kpis)

    st.markdown("<div style='margin-bottom: 20px;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1], gap="medium")
    with col_left:
        render_cctv_viewer(
            camera_id=active_cam,
            df_filtered=df_filtered,
            mode=mode,
        )
    with col_right:
        render_congestion_heatmap(
            df_filtered=df_filtered,
            colormap=colormap,
            zones_cfg=zones_cfg,
            camera_id=active_cam,
        )

    render_zone_congestion_analysis(
        df_filtered=df_filtered,
        df_zone_metrics=df_zone_metrics,
    )

    render_query_panel(
        camera_id=active_cam,
        time_range=time_range,
    )

    st.markdown(
        """
        <div style="border-top: 1px solid #30363d; margin-top: 40px; padding: 20px 0; font-size: 0.75rem; color: #8b949e; display: flex; justify-content: space-between; align-items: center;">
            <div>
                <strong>Campus Vision AI</strong> | HackAP Problem Track 5 | Model: YOLOv11n-pose + ByteTrack + Metric Homography
            </div>
            <div style="font-family: monospace;">
                DATABASE: SQLite3 (WAL Mode) | RAG: Local Ollama (qwen2.5:7b)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
