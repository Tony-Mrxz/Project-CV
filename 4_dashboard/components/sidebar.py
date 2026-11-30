"""
4_dashboard/components/sidebar.py
---------------------------------
Sidebar controls for Campus Vision AI (Schema A).
"""

from __future__ import annotations

import datetime
import glob
import os
import subprocess
import sys
from typing import Any, Dict

import streamlit as st

from utils.analytics import get_dataset_time_bounds, get_registered_cameras
from utils.database import get_data_provenance_summary


def _format_ts(ts: float) -> str:
    """Format timestamp_sec cleanly for both relative seconds and Unix epoch."""
    if ts > 1_000_000_000:
        return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    total_s = max(0, int(round(ts)))
    h = total_s // 3600
    m = (total_s % 3600) // 60
    s = total_s % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def render_sidebar() -> Dict[str, Any]:
    """Render operator controls in the Streamlit sidebar."""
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
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("### 🎛️ Ingestion Mode")
    mode = st.sidebar.radio(
        "Surveillance Stream Source",
        options=["Historical Archive (.mp4 / DB)", "Live Stream Ingestion"],
        index=0,
        help="Switch between archived CCTV logs and live stream monitoring.",
    )
    if mode == "Live Stream Ingestion":
        st.sidebar.info(
            "📡 **Live Stream Mode**: Refresh dashboard while `2_cv_engine/tracker_pipeline.py --source 0` "
            "(or RTSP URL) writes detections into `data/campus_vision.db`."
        )
    else:
        st.sidebar.info("📼 **Archive Mode**: Querying stored SQLite surveillance telemetry.")

        st.sidebar.markdown(
            """
            <div style="background: #161b22; border: 1px solid #388bfd; border-radius: 6px; padding: 10px; margin: 12px 0 8px 0;">
                <div style="font-weight: 700; color: #58a6ff; font-size: 0.85rem; margin-bottom: 4px;">
                    📥 Insert MP4 Video Feed
                </div>
                <div style="font-size: 0.72rem; color: #8b949e;">
                    Insert a local .mp4 to run YOLOv11n-pose + ByteTrack & update metrics.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        uploaded_video = st.sidebar.file_uploader(
            "Upload .mp4 Video File",
            type=["mp4"],
            key="sidebar_mp4_uploader",
        )

        existing_mp4s = sorted(glob.glob(os.path.join("data", "videos", "*.mp4")))
        existing_choice = None
        if existing_mp4s:
            existing_choice = st.sidebar.selectbox(
                "Or pick from data/videos/",
                options=["-- Upload file above --"] + existing_mp4s,
                index=0,
                key="sidebar_existing_video_select",
            )

        default_name = "cam_custom01"
        if existing_choice and existing_choice != "-- Upload file above --":
            default_name = os.path.splitext(os.path.basename(existing_choice))[0]

        custom_cam_id = st.sidebar.text_input("Camera Channel ID", value=default_name, key="sidebar_cam_id_input")
        max_f = st.sidebar.number_input(
            "Frames to Process",
            min_value=30,
            max_value=3000,
            value=120,
            step=30,
            key="sidebar_max_f",
        )

        if st.sidebar.button("🚀 Process & Ingest MP4", key="btn_ingest_mp4", use_container_width=True):
            target_video_path = None
            if uploaded_video is not None:
                save_dir = os.path.join("data", "videos")
                os.makedirs(save_dir, exist_ok=True)
                target_video_path = os.path.join(save_dir, f"{custom_cam_id}.mp4")
                with open(target_video_path, "wb") as f:
                    f.write(uploaded_video.getbuffer())
            elif existing_choice and existing_choice != "-- Upload file above --":
                target_video_path = existing_choice

            if not target_video_path or not os.path.exists(target_video_path):
                st.sidebar.error("Please upload an .mp4 or pick one from data/videos/.")
            else:
                with st.sidebar.status(f"Processing {custom_cam_id}..."):
                    st.write("Running YOLOv11n-pose + ByteTrack...")
                    res = subprocess.run(
                        [
                            sys.executable,
                            "1_ingestion/ingest_video.py",
                            "--video",
                            target_video_path,
                            "--cam_id",
                            custom_cam_id,
                            "--max-frames",
                            str(max_f),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if res.returncode == 0:
                        st.sidebar.success(f"Channel {custom_cam_id} ingested!")
                        st.rerun()
                    else:
                        st.sidebar.error(f"Processing failed: {res.stderr or res.stdout}")

    st.sidebar.markdown("### 📷 Camera Selection")
    cams = get_registered_cameras()
    cam_options = ["ALL CAMERAS"] + [c["camera_id"] for c in cams]
    cam_labels = {"ALL CAMERAS": "🌐 ALL CAMERAS (Unified View)"}
    for c in cams:
        cam_labels[c["camera_id"]] = (
            f"📹 {c['camera_id']} ({c.get('location_zone', 'Unassigned')} · {c.get('det_count', 0)})"
        )

    selected_cam_raw = st.sidebar.selectbox(
        "Select Active CCTV Feed",
        options=cam_options,
        format_func=lambda x: cam_labels.get(x, x),
        index=0,
    )
    selected_camera = "ALL" if selected_cam_raw == "ALL CAMERAS" else selected_cam_raw

    st.sidebar.markdown("### ⏱️ Timestamp Filter")
    cam_arg = selected_camera if selected_camera != "ALL" else None
    min_ts_db, max_ts_db = get_dataset_time_bounds(camera_id=cam_arg)

    if max_ts_db > min_ts_db:
        span = max_ts_db - min_ts_db
        step = max(1.0, round(span / 100.0, 1)) if span > 10 else max(0.1, round(span / 20.0, 2))
        time_range = st.sidebar.slider(
            "Time Range (timestamp_sec)",
            min_value=float(min_ts_db),
            max_value=float(max_ts_db),
            value=(float(min_ts_db), float(max_ts_db)),
            step=float(step),
            help="Filter detections by timestamp_sec.",
        )
        st.sidebar.caption(
            f"🕒 `{_format_ts(time_range[0])}` → `{_format_ts(time_range[1])}` "
            f"({time_range[1] - time_range[0]:.1f}s)"
        )
    else:
        time_range = (float(min_ts_db), float(max_ts_db))
        st.sidebar.caption(f"🕒 Snapshot: `{_format_ts(min_ts_db)}`")

    st.sidebar.markdown("### 🎨 Heatmap Palette")
    colormap_choice = st.sidebar.selectbox(
        "Density Colormap",
        options=["inferno", "jet", "viridis"],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🛡️ Database Diagnostics")
    diag = get_data_provenance_summary()
    status_badge = (
        '<span style="color: #00e676;">● CONNECTED</span>'
        if diag.get("connected")
        else '<span style="color: #ff1744;">● DISCONNECTED</span>'
    )
    st.sidebar.markdown(
        f"""
        <div style="background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 10px; font-size: 0.8rem;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="color: #8b949e;">Detections:</span>
                <strong style="color: #c9d1d9;">{diag['total_records']}</strong>
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="color: #8b949e;">Zone Windows:</span>
                <span style="color: #58a6ff;">{diag['zone_metrics_windows']}</span>
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="color: #8b949e;">Active Cameras:</span>
                <span style="color: #c9d1d9;">{diag['camera_count']}</span>
            </div>
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="color: #8b949e;">Occluded Tracks:</span>
                <span style="color: #ff9100;">{diag['occluded_count']}</span>
            </div>
            <div style="display: flex; justify-content: space-between;">
                <span style="color: #8b949e;">SQLite Status:</span>
                {status_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return {
        "mode": mode,
        "camera_id": selected_camera,
        "time_range": time_range,
        "colormap": colormap_choice,
    }
