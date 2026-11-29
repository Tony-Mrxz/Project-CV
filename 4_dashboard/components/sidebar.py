"""
Campus Vision AI - Sidebar Controls Component
Provides mode selection (Live Stream vs Historical DVR), camera switching,
timestamp range filtering, and system hardware status diagnostics.
"""

import streamlit as st
import datetime
from typing import Dict, Any, Tuple, Optional
from utils.analytics import get_registered_cameras, get_dataset_time_bounds
from utils.database import get_data_provenance_summary

def render_sidebar() -> Dict[str, Any]:
    """
    Renders operator surveillance controls in the Streamlit sidebar.
    Returns dictionary with selected control parameters:
    - mode: 'Live Stream Ingestion' | 'Historical DVR Archive'
    - camera_id: 'ALL' | specific camera ID
    - time_range: (min_ts, max_ts) in seconds
    - provenance_filter: 'ALL' | 'REAL_ONLY' | 'SYNTHETIC_ONLY'
    - colormap: 'inferno' | 'jet'
    """
    st.sidebar.markdown(
        """
        <div style="padding: 10px 0 15px 0; border-bottom: 1px solid #30363d; margin-bottom: 15px;">
            <div style="font-size: 1.3rem; font-weight: 700; color: #00e5ff; letter-spacing: 1px;">
                👁️ CAMPUS VISION AI
            </div>
            <div style="font-size: 0.75rem; color: #8b949e; text-transform: uppercase; letter-spacing: 1px;">
                Surveillance Operations Console
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 1. Mode Selector
    st.sidebar.markdown("### 🎛️ Ingestion Mode")
    mode = st.sidebar.radio(
        "Surveillance Stream Source",
        options=["Historical DVR Archive", "Live Stream Ingestion"],
        index=0,
        help="Switch between historical surveillance timeline and simulated live RTSP ingestion."
    )

    if mode == "Live Stream Ingestion":
        st.sidebar.warning(
            "⚠️ **Live RTSP Stream Offline**: Genuine live camera ingestion hardware is not connected. "
            "Displaying latest stored frames as preview (not a simulated live video feed)."
        )
    else:
        st.sidebar.info("📼 **Historical DVR**: Querying forensic telemetry database.")

    # 2. Camera Selector
    st.sidebar.markdown("### 📷 Camera Selection")
    cams = get_registered_cameras()
    cam_options = ["ALL CAMERAS"] + [c["camera_id"] for c in cams]
    
    # Format labels
    cam_labels = {
        "ALL CAMERAS": "🌐 ALL CAMERAS (Global Campus View)"
    }
    for c in cams:
        cam_labels[c["camera_id"]] = f"📹 {c['camera_id']} ({c.get('location_zone', 'Campus')})"

    selected_cam_raw = st.sidebar.selectbox(
        "Select Active CCTV Feed",
        options=cam_options,
        format_func=lambda x: cam_labels.get(x, x),
        index=0
    )
    selected_camera = "ALL" if selected_cam_raw == "ALL CAMERAS" else selected_cam_raw

    # 3. Time Range Slider
    st.sidebar.markdown("### ⏱️ Timestamp DVR Filter")
    cam_arg = selected_camera if selected_camera != "ALL" else None
    min_ts_db, max_ts_db = get_dataset_time_bounds(camera_id=cam_arg)

    # Convert seconds of day to readable string HH:MM:SS
    def sec_to_str(s: int) -> str:
        h = s // 3600
        m = (s % 3600) // 60
        sec = s % 60
        return f"{h:02d}:{m:02d}:{sec:02d}"

    if min_ts_db < max_ts_db:
        time_range = st.sidebar.slider(
            "Time Range (timestamp_sec)",
            min_value=min_ts_db,
            max_value=max_ts_db,
            value=(min_ts_db, max_ts_db),
            step=30,
            format="%d",
            help="Filter detections by surveillance timeline seconds."
        )
        st.sidebar.caption(f"🕒 **Selected Window**: `{sec_to_str(time_range[0])}` → `{sec_to_str(time_range[1])}` (Duration: {time_range[1] - time_range[0]}s)")
    else:
        time_range = (min_ts_db, max_ts_db)
        st.sidebar.caption(f"🕒 Single timestamp snapshot: `{sec_to_str(min_ts_db)}`")

    # Heatmap visual styling option
    st.sidebar.markdown("### 🎨 Heatmap Palette")
    colormap_choice = st.sidebar.selectbox(
        "Density Colormap",
        options=["inferno", "jet"],
        index=0,
        help="Select colormap for the 2D Gaussian KDE surface."
    )

    # 4. Data Provenance & Diagnostics
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🛡️ Data Provenance & Health")
    prov = get_data_provenance_summary()
    st.sidebar.markdown(
        f"""
        <div style="background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 10px; font-size: 0.8rem;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="color: #8b949e;">Total Logs:</span>
                <strong style="color: #c9d1d9;">{prov['total_records']}</strong>
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="color: #8b949e;">Real Detections:</span>
                <span style="color: #58a6ff;">{prov['real_detections']}</span>
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="color: #8b949e;">Synthetic Demo:</span>
                <span style="color: #e3b341;">{prov['synthetic_detections']} (Hackathon)</span>
            </div>
            <div style="display: flex; justify-content: space-between;">
                <span style="color: #8b949e;">Database Status:</span>
                <span style="color: #00e676;">● CONNECTED</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    return {
        "mode": mode,
        "camera_id": selected_camera,
        "time_range": time_range,
        "colormap": colormap_choice,
        "provenance_filter": "ALL"
    }
