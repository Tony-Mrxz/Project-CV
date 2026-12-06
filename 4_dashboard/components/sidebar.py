"""
4_dashboard/components/sidebar.py
---------------------------------
Sidebar controls for Campus Vision AI (Schema A).
"""

from __future__ import annotations

import datetime
import glob
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Dict

import streamlit as st

from utils.analytics import get_dataset_time_bounds, get_registered_cameras
from utils.database import DEFAULT_DB_PATH, get_data_provenance_summary, get_db_connection


def _format_ts(ts: float) -> str:
    """Format timestamp_sec cleanly for both relative seconds and Unix epoch."""
    if ts > 1_000_000_000:
        return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    total_s = max(0, int(round(ts)))
    h = total_s // 3600
    m = (total_s % 3600) // 60
    s = total_s % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def _clear_all_history() -> None:
    """Delete all stored detections, zone metrics, and generated media artifacts."""
    try:
        conn = get_db_connection(DEFAULT_DB_PATH)
        conn.execute("DELETE FROM detections;")
        conn.execute("DELETE FROM zone_metrics;")
        try:
            conn.execute("DELETE FROM track_appearances;")
        except Exception:
            pass
        conn.commit()
        conn.close()
    except Exception:
        pass

    root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    patterns = [
        os.path.join(root_dir, "data", "crops", "*.jpg"),
        os.path.join(root_dir, "data", "frames", "*.jpg"),
        os.path.join(root_dir, "data", "frames", "*.png"),
        os.path.join(root_dir, "data", "videos", "*.mp4"),
        os.path.join(root_dir, "data", "videos", "*.avi"),
        os.path.join(root_dir, "data", "videos", "*.mov"),
        os.path.join(root_dir, "data", "homography_*.npy"),
        os.path.join(root_dir, "data", "zones_*.json"),
        os.path.join(root_dir, "data", "calibration_*_preview.jpg"),
        os.path.join(root_dir, "assets", "images", "cam_*_frame.jpg"),
    ]
    for pat in patterns:
        for file_path in glob.glob(pat):
            base = os.path.basename(file_path)
            if base in ("cam_01_frame.jpg", "cam_02_frame.jpg"):
                continue
            try:
                os.remove(file_path)
            except OSError:
                pass

    frames_root = os.path.join(root_dir, "data", "frames")
    if os.path.isdir(frames_root):
        for entry in os.listdir(frames_root):
            sub_path = os.path.join(frames_root, entry)
            if os.path.isdir(sub_path):
                shutil.rmtree(sub_path, ignore_errors=True)

    for key in list(st.session_state.keys()):
        if (
            key in ("last_rag_result", "current_ai_query", "rag_chat_history", "rag_scope_sig", "active_camera_select")
            or str(key).startswith("frame_pos_")
        ):
            st.session_state.pop(key, None)


def render_sidebar() -> Dict[str, Any]:
    """Render operator controls in the Streamlit sidebar."""
    st.sidebar.markdown(
        """
        <div style="padding: 10px 0 15px 0; border-bottom: 1px solid #30363d; margin-bottom: 15px; font-family: Arial, Helvetica, sans-serif;">
            <div style="font-size: 1.25rem; font-weight: 700; color: #00e5ff; letter-spacing: 1px;">
                CAMPUS VISION AI
            </div>
            <div style="font-size: 0.72rem; color: #8b949e; text-transform: uppercase; letter-spacing: 1px; margin-top: 2px;">
                Surveillance Operations Console
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown("### Ingestion Mode")
    mode = st.sidebar.radio(
        "Surveillance Stream Source",
        options=["Historical Archive (.mp4 / DB)", "Live Stream Ingestion"],
        index=0,
        help="Switch between archived CCTV logs and live stream monitoring.",
    )
    if mode == "Live Stream Ingestion":
        st.sidebar.markdown(
            """
            <div style="background: #131b26; border: 1px solid #30363d; border-radius: 12px; padding: 10px; font-size: 0.78rem; color: #8b949e; font-family: Arial, Helvetica, sans-serif;">
                <strong style="color: #ffd600;">Live Stream Mode:</strong> Refresh dashboard while
                <code>2_cv_engine/tracker_pipeline.py --source 0</code> (or RTSP URL) writes detections into <code>data/campus_vision.db</code>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            """
            <div style="background: #131b26; border: 1px solid #30363d; border-radius: 12px; padding: 10px; font-size: 0.78rem; color: #8b949e; font-family: Arial, Helvetica, sans-serif;">
                <strong style="color: #58a6ff;">Archive Mode:</strong> Querying stored SQLite surveillance telemetry.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.sidebar.markdown(
            """
            <div style="background: #161b22; border: 1px solid #388bfd; border-radius: 12px; padding: 10px 12px; margin: 12px 0 8px 0; font-family: Arial, Helvetica, sans-serif;">
                <div style="font-weight: 700; color: #58a6ff; font-size: 0.85rem; margin-bottom: 4px;">
                    Insert MP4 Video Feed
                </div>
                <div style="font-size: 0.72rem; color: #8b949e;">
                    Upload a local .mp4 file (up to 800 MB). Leave frames at <code>0</code> for complete video processing.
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

        default_name = "cam_01"
        if uploaded_video is not None:
            default_name = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(uploaded_video.name)[0]) or "cam_01"
        elif existing_choice and existing_choice != "-- Upload file above --":
            default_name = os.path.splitext(os.path.basename(existing_choice))[0]

        custom_cam_id = st.sidebar.text_input("Camera Channel ID", value=default_name, key="sidebar_cam_id_input")
        start_time_str = st.sidebar.text_input(
            "Clip Start Time (24h HH:MM)",
            value="00:00",
            key="sidebar_start_time",
            help="Optional wall-clock start time (e.g. 13:00 for 1:00 PM). Leave 00:00 for video-relative seconds.",
        )
        max_f = st.sidebar.number_input(
            "Frames to Process (0 = Full Video)",
            min_value=0,
            max_value=20000,
            value=0,
            step=50,
            key="sidebar_max_f",
        )

        if st.sidebar.button("Process & Ingest MP4", key="btn_ingest_mp4", use_container_width=True):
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
                st.sidebar.error("Please upload an .mp4 file or pick one from data/videos/.")
            else:
                with st.sidebar.status(f"Processing {custom_cam_id}..."):
                    st.write("Running LAB-CLAHE + YOLOv11n-pose + ByteTrack...")
                    res = subprocess.run(
                        [
                            sys.executable,
                            "1_ingestion/ingest_video.py",
                            "--video",
                            target_video_path,
                            "--cam_id",
                            custom_cam_id,
                            "--start-time",
                            (start_time_str.strip() or "00:00"),
                            "--max-frames",
                            str(max_f),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if res.returncode == 0:
                        st.session_state["pending_select_cam"] = custom_cam_id
                        st.session_state["rag_chat_history"] = []
                        st.session_state.pop("last_rag_result", None)
                        st.session_state[f"frame_pos_{custom_cam_id}"] = 0
                        st.sidebar.success(f"Channel {custom_cam_id} ingested & synced!")
                        st.rerun()
                    else:
                        st.sidebar.error(f"Processing failed: {res.stderr or res.stdout}")

    st.sidebar.markdown("### Camera Selection")
    cams = get_registered_cameras()
    # Registered cameras are ordered by most recently ingested first
    cam_options = [c["camera_id"] for c in cams] + ["ALL CAMERAS"]
    cam_labels = {"ALL CAMERAS": "ALL CAMERAS (Unified View)"}
    for idx, c in enumerate(cams):
        tag = " [LATEST]" if idx == 0 else ""
        cam_labels[c["camera_id"]] = (
            f"{c['camera_id']}{tag} ({c.get('location_zone', 'Unassigned')} - {c.get('det_count', 0)})"
        )

    pending_cam = st.session_state.pop("pending_select_cam", None)
    if pending_cam and pending_cam in cam_options:
        st.session_state["active_camera_select"] = pending_cam
    elif "active_camera_select" not in st.session_state or st.session_state["active_camera_select"] not in cam_options:
        st.session_state["active_camera_select"] = cam_options[0]

    selected_cam_raw = st.sidebar.selectbox(
        "Select Active CCTV Feed",
        options=cam_options,
        format_func=lambda x: cam_labels.get(x, x),
        key="active_camera_select",
    )
    selected_camera = "ALL" if selected_cam_raw == "ALL CAMERAS" else selected_cam_raw

    diag = get_data_provenance_summary()

    st.sidebar.markdown("### Timestamp Filter")
    cam_arg = selected_camera if selected_camera != "ALL" else None
    if diag.get("total_records", 0) == 0:
        time_range = (0.0, 0.0)
        st.sidebar.caption("No timestamp records available yet.")
    else:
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
                key=f"ts_slider_{selected_camera}",
                help="Filter detections by timestamp_sec.",
            )
            st.sidebar.caption(
                f"Window: `{_format_ts(time_range[0])}` to `{_format_ts(time_range[1])}` "
                f"({time_range[1] - time_range[0]:.1f}s)"
            )
        else:
            time_range = (float(min_ts_db), float(max_ts_db))
            st.sidebar.caption(f"Snapshot: `{_format_ts(min_ts_db)}`")

    st.sidebar.markdown("### Heatmap Palette")
    colormap_choice = st.sidebar.selectbox(
        "Density Colormap",
        options=["inferno", "jet", "viridis"],
        index=0,
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Database Diagnostics")
    status_badge = (
        '<span style="color: #00e676; background: #122822; border: 1px solid #00e676; border-radius: 999px; padding: 1px 8px; font-size: 0.7rem; font-family: \'Courier New\', Courier, monospace;">CONNECTED</span>'
        if diag.get("connected")
        else '<span style="color: #ff1744; background: #2d1419; border: 1px solid #ff1744; border-radius: 999px; padding: 1px 8px; font-size: 0.7rem; font-family: \'Courier New\', Courier, monospace;">DISCONNECTED</span>'
    )
    st.sidebar.markdown(
        f"""
        <div style="background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 10px 12px; font-size: 0.8rem; font-family: Arial, Helvetica, sans-serif; margin-bottom: 10px;">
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
            <div style="display: flex; justify-content: space-between; margin-bottom: 6px;">
                <span style="color: #8b949e;">Occluded Tracks:</span>
                <span style="color: #ff9100;">{diag['occluded_count']}</span>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #8b949e;">SQLite Status:</span>
                {status_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.sidebar.button("Clear All History", key="btn_clear_history", use_container_width=True):
        _clear_all_history()
        st.rerun()

    return {
        "mode": mode,
        "camera_id": selected_camera,
        "time_range": time_range,
        "colormap": colormap_choice,
    }
