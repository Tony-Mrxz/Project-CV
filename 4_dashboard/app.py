"""
4_dashboard/app.py
------------------
Campus Vision AI - Surveillance Operations Console (Schema A).
"""

import glob
import importlib
import json
import os
import re
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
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
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #0e1117 !important;
        color: #c9d1d9 !important;
        font-family: Arial, Helvetica, sans-serif !important;
    }
    h1, h2, h3, h4, p, label, .stMarkdown, .stCaption {
        color: #c9d1d9;
        font-family: Arial, Helvetica, sans-serif;
    }
    code, pre, kbd, samp {
        background-color: #21262d !important;
        color: #58a6ff !important;
        border: 1px solid #30363d !important;
        border-radius: 8px !important;
        padding: 2px 6px !important;
        font-family: "Courier New", Courier, monospace !important;
    }
    div[data-testid="stVerticalBlock"] > div { border-color: #30363d; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #131720 !important;
        border: 1px solid #30363d !important;
        border-radius: 14px !important;
        overflow: hidden !important;
    }
    div[data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 14px !important;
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
        font-family: "Courier New", Courier, monospace;
    }
    /* Smooth rounded corners for images, charts, buttons, inputs, expanders, and alerts */
    [data-testid="stImage"] img,
    [data-testid="stImage"] > div {
        border-radius: 12px !important;
        overflow: hidden !important;
    }
    [data-testid="stPyplot"],
    [data-testid="stPyplot"] > div,
    [data-testid="stAltairChart"],
    [data-testid="stAltairChart"] > div,
    [data-testid="stAltairChart"] canvas {
        border-radius: 12px !important;
        overflow: hidden !important;
    }
    .stButton>button {
        background-color: #161b22 !important;
        color: #58a6ff !important;
        border: 1px solid #30363d !important;
        border-radius: 10px !important;
        font-size: 0.82rem;
        font-family: Arial, Helvetica, sans-serif;
        transition: all 0.15s ease;
    }
    .stButton>button:hover {
        background-color: #21262d !important;
        border-color: #58a6ff !important;
        color: #ffffff !important;
    }
    .stButton>button[kind="primary"] {
        background-color: #00b8d4 !important;
        color: #0e1117 !important;
        border: 1px solid #00e5ff !important;
        font-weight: 700 !important;
    }
    div[data-testid="stFormSubmitButton"]>button {
        background-color: #1f6feb !important;
        color: #ffffff !important;
        border: 1px solid #388bfd !important;
        border-radius: 10px !important;
        font-weight: 600;
        font-family: Arial, Helvetica, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #161b22 !important;
        border-right: 1px solid #30363d !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown p {
        color: #c9d1d9 !important;
    }
    div[data-testid="stExpander"] details {
        background-color: #161b22 !important;
        border: 1px solid #30363d !important;
        border-radius: 14px !important;
        color: #c9d1d9 !important;
        overflow: hidden !important;
    }
    div[data-testid="stExpander"] summary,
    div[data-testid="stExpander"] summary span {
        color: #c9d1d9 !important;
    }
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #0e1117 !important;
        border: 1px dashed #30363d !important;
        border-radius: 12px !important;
        color: #c9d1d9 !important;
    }
    section[data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stFileUploaderDropzone"] span,
    div[data-testid="stFileUploaderFile"] {
        color: #c9d1d9 !important;
        background-color: #161b22 !important;
        border-radius: 10px !important;
    }
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"] > input,
    div[data-baseweb="select"] > div,
    .stTextInput input,
    .stNumberInput input {
        background-color: #0e1117 !important;
        color: #c9d1d9 !important;
        border-color: #30363d !important;
        border-radius: 10px !important;
    }
    div[data-testid="stNumberInput"] button {
        background-color: #161b22 !important;
        color: #c9d1d9 !important;
        border-color: #30363d !important;
        border-radius: 8px !important;
    }
    div[data-testid="stForm"] {
        background-color: #131720 !important;
        border: 1px solid #30363d !important;
        border-radius: 14px !important;
    }
    div[data-testid="stAlert"] {
        background-color: #131b26 !important;
        border: 1px solid #30363d !important;
        border-radius: 12px !important;
        color: #c9d1d9 !important;
    }
    /* Horizontal scrollable mini-slide filmstrip */
    [data-testid="stVerticalBlock"]:has(#slide-strip-anchor) > [data-testid="stHorizontalBlock"],
    [data-testid="stVerticalBlockBorderWrapper"]:has(#slide-strip-anchor) [data-testid="stHorizontalBlock"] {
        display: flex !important;
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        overflow-x: auto !important;
        overflow-y: hidden !important;
        gap: 10px !important;
        padding: 6px 4px 12px 4px !important;
        scrollbar-color: #388bfd #161b22;
        scrollbar-width: thin;
    }
    [data-testid="stVerticalBlock"]:has(#slide-strip-anchor) > [data-testid="stHorizontalBlock"] > div,
    [data-testid="stVerticalBlockBorderWrapper"]:has(#slide-strip-anchor) [data-testid="stHorizontalBlock"] > div {
        flex: 0 0 138px !important;
        min-width: 138px !important;
        max-width: 138px !important;
        width: 138px !important;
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
from utils.database import get_data_provenance_summary, init_db  # noqa: E402
import components.cctv_viewer as cctv_viewer_component  # noqa: E402
import components.heatmap as heatmap_component  # noqa: E402
import components.kpi_cards as kpi_cards_component  # noqa: E402
import components.query_panel as query_panel_component  # noqa: E402
import components.sidebar as sidebar_component  # noqa: E402
import components.zone_chart as zone_chart_component  # noqa: E402

_FRAME_FILE_RE = re.compile(r"frame_(\d+)_t([0-9]+(?:\.[0-9]+)?)\.jpg$")
_CROP_FRAME_RE = re.compile(r"_(\d+)\.jpg$")


def _ensure_split_frames_for_camera(cam: str, min_frames: int = 25) -> None:
    """
    Ensure `data/frames/<cam>/` contains split frames from `data/videos/<cam>.mp4`
    (extracting at least `min_frames` evenly spaced frames plus all detection frames).
    """
    cam_dir = os.path.join("data", "frames", cam)
    existing = glob.glob(os.path.join(cam_dir, "frame_*_t*.jpg"))
    if len(existing) >= min_frames:
        return

    video_path = os.path.join("data", "videos", f"{cam}.mp4")
    if not os.path.isfile(video_path):
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 1.0 else 25.0
        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        cam_df = fetch_detections_dataframe(camera_id=cam)
        grouped: dict[int, tuple[float, list[dict]]] = {}
        if cam_df is not None and not cam_df.empty:
            for _, row in cam_df.iterrows():
                ts = float(row["timestamp_sec"])
                crop_p = str(row.get("crop_path") or "")
                m = _CROP_FRAME_RE.search(os.path.basename(crop_p))
                f_idx = int(m.group(1)) if m else max(0, int(round(ts * fps)))
                if f_idx not in grouped:
                    grouped[f_idx] = (ts, [])
                grouped[f_idx][1].append(row.to_dict())

        # Guarantee at least `min_frames` uniformly spaced frames across the full video
        target_count = min(max(min_frames, 25), max(total_video_frames, 1))
        if total_video_frames > 0:
            for idx_val in np.linspace(0, total_video_frames - 1, target_count, dtype=int):
                f_idx = int(idx_val)
                if f_idx not in grouped:
                    grouped[f_idx] = (round(f_idx / fps, 3), [])

        os.makedirs(cam_dir, exist_ok=True)
        for f_idx, (ts, rows) in sorted(grouped.items()):
            out_path = os.path.join(cam_dir, f"frame_{f_idx:06d}_t{ts:.3f}.jpg")
            if os.path.isfile(out_path):
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            for rec in rows:
                try:
                    b = json.loads(rec.get("bbox_json") or "{}")
                    cv2.rectangle(
                        frame,
                        (int(b["x1"]), int(b["y1"])),
                        (int(b["x2"]), int(b["y2"])),
                        (0, 230, 118),
                        2,
                    )
                    cv2.putText(
                        frame,
                        f"ID:{rec.get('track_id')} {rec.get('zone_id') or ''}",
                        (int(b["x1"]), max(20, int(b["y1"]) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 230, 118),
                        2,
                    )
                except Exception:
                    continue
            cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    finally:
        cap.release()


def _discover_split_frames(
    camera_id: str,
    df_filtered: pd.DataFrame,
    time_range: tuple[float, float],
) -> list[dict]:
    """Discover split per-frame JPEGs saved during video processing."""
    frames_root = os.path.join("data", "frames")
    candidate_cams: list[str] = []
    if camera_id and camera_id != "ALL":
        candidate_cams = [camera_id]
    elif df_filtered is not None and not df_filtered.empty and "camera_id" in df_filtered.columns:
        candidate_cams = [str(c) for c in df_filtered["camera_id"].dropna().unique().tolist()]

    min_t, max_t = time_range
    apply_range = max_t > min_t

    discovered: list[dict] = []
    for cam in candidate_cams:
        _ensure_split_frames_for_camera(cam, min_frames=25)
        cam_dir = os.path.join(frames_root, cam)
        if not os.path.isdir(cam_dir):
            continue
        for path in sorted(glob.glob(os.path.join(cam_dir, "frame_*_t*.jpg"))):
            match = _FRAME_FILE_RE.search(os.path.basename(path))
            if not match:
                continue
            f_idx = int(match.group(1))
            f_ts = float(match.group(2))
            if apply_range and not (min_t - 0.005 <= f_ts <= max_t + 0.005):
                continue
            discovered.append(
                {
                    "camera_id": cam,
                    "frame_idx": f_idx,
                    "timestamp_sec": f_ts,
                    "path": path.replace("\\", "/"),
                }
            )
        if discovered:
            break

    discovered.sort(key=lambda item: (item["timestamp_sec"], item["frame_idx"]))
    return discovered


def _sample_slide_frames(split_frames: list[dict], target_slides: int = 30) -> list[dict]:
    """
    Return at least 25 evenly spaced slides spanning the full video (or all frames
    when total <= target_slides).
    """
    if len(split_frames) <= target_slides:
        return split_frames
    indices = np.linspace(0, len(split_frames) - 1, max(25, target_slides), dtype=int)
    seen: set[int] = set()
    sampled: list[dict] = []
    for idx in indices.tolist():
        if idx not in seen:
            seen.add(idx)
            sampled.append(split_frames[idx])
    return sampled


def _slice_frame_detections(df_filtered: pd.DataFrame, selected_frame: dict | None) -> pd.DataFrame:
    """Return rows in `df_filtered` belonging to `selected_frame`."""
    if selected_frame is None or df_filtered is None or df_filtered.empty:
        return pd.DataFrame()
    cam = selected_frame["camera_id"]
    ts = float(selected_frame["timestamp_sec"])
    mask = (df_filtered["timestamp_sec"] - ts).abs() <= 0.002
    if "camera_id" in df_filtered.columns:
        mask = mask & (df_filtered["camera_id"] == cam)
    return df_filtered[mask].copy()


# Ensure Schema-A tables exist without overwriting any existing detections
try:
    init_db()
except Exception as exc:
    st.error(f"Database initialization warning: {exc}")


def main() -> None:
    importlib.reload(sidebar_component)
    importlib.reload(kpi_cards_component)
    importlib.reload(cctv_viewer_component)
    importlib.reload(heatmap_component)
    importlib.reload(zone_chart_component)
    importlib.reload(query_panel_component)

    controls = sidebar_component.render_sidebar()
    active_cam = controls["camera_id"]
    time_range = controls["time_range"]
    mode = controls["mode"]
    colormap = controls["colormap"]

    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: flex-start; padding: 14px 18px; margin-bottom: 16px; background: #131720; border: 1px solid #30363d; border-radius: 14px;">
            <div>
                <div style="display: flex; align-items: center; gap: 12px; flex-wrap: wrap;">
                    <span style="font-size: 1.85rem; font-weight: 800; color: #ffffff; letter-spacing: -0.5px;">
                        CAMPUS VISION AI
                    </span>
                    <span style="background: #122822; border: 1px solid #00e676; border-radius: 999px; padding: 3px 12px; font-size: 0.72rem; color: #00e676; font-family: 'Courier New', Courier, monospace; font-weight: 600; display: inline-flex; align-items: center; gap: 6px;">
                        <span style="width: 7px; height: 7px; border-radius: 999px; background: #00e676; display: inline-block;"></span>
                        SURVEILLANCE ONLINE
                    </span>
                    <span style="background: #1c2738; border: 1px solid #388bfd; border-radius: 999px; padding: 3px 12px; font-size: 0.72rem; color: #58a6ff; font-family: 'Courier New', Courier, monospace;">
                        ACTIVE FEED: """
        + active_cam
        + """
                    </span>
                </div>
                <div style="font-size: 0.85rem; color: #8b949e; margin-top: 4px;">
                    LAB-CLAHE Ingestion, Pose-Based Occlusion Grounding, Metric Homography &amp; Ollama Text-to-SQL RAG
                </div>
            </div>
            <div style="text-align: right; font-family: 'Courier New', Courier, monospace; font-size: 0.75rem; color: #8b949e;">
                <div>MODE: <span style="color: #00e5ff;">"""
        + mode.upper()
        + """</span></div>
                <div>SCHEMA: <span style="color: #00e676;">SQLite3 WAL (Schema A)</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # MP4 Video Ingestion Studio
    with st.expander("Insert & Ingest MP4 CCTV Video File (up to 800 MB)", expanded=False):
        st.markdown(
            """
            <div style="background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 12px; margin-bottom: 12px; font-size: 0.82rem; color: #8b949e; font-family: Arial, Helvetica, sans-serif;">
                <strong style="color: #00e5ff;">MP4 Pipeline Runner:</strong> Upload or select an <code>.mp4</code> CCTV recording (up to 800 MB).
                Leave <strong>Max Frames</strong> at <code>0</code> to process the complete video, generate horizontal mini-slides, and sync the AI query engine automatically.
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_up1, c_up2, c_up3 = st.columns([2, 1, 1])
        with c_up1:
            uploaded_file = st.file_uploader("Upload local .mp4 video file (Max 800 MB)", type=["mp4"], key="main_mp4_uploader")
            existing_mp4s = sorted(glob.glob(os.path.join("data", "videos", "*.mp4")))
            existing_choice = None
            if existing_mp4s:
                existing_choice = st.selectbox(
                    "Or select existing video in data/videos/",
                    options=["-- None (Upload file above) --"] + existing_mp4s,
                    index=0,
                    key="existing_mp4_select",
                )
        with c_up2:
            default_cam_name = "cam_01"
            if uploaded_file is not None:
                default_cam_name = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(uploaded_file.name)[0]) or "cam_01"
            elif existing_choice and existing_choice != "-- None (Upload file above) --":
                default_cam_name = os.path.splitext(os.path.basename(existing_choice))[0]
            cam_name = st.text_input("Camera Channel ID", value=default_cam_name, key="main_cam_id_input")
            start_f = st.number_input("Start Frame (skip intro)", min_value=0, value=0, step=10, key="main_start_frame")
        with c_up3:
            max_frames_to_run = st.number_input(
                "Max Frames (0 = Full Video)",
                min_value=0,
                max_value=20000,
                value=0,
                step=50,
                key="main_max_frames",
            )
            interactive_cal = st.checkbox(
                "OpenCV 4-Point GUI",
                value=False,
                help="Check to open interactive window to click 4 floor corners (leave unchecked for auto-calibration)",
            )

        if st.button("Process & Ingest MP4 Video", key="btn_run_mp4_ingest", use_container_width=True):
            target_path = None
            if uploaded_file is not None:
                os.makedirs(os.path.join("data", "videos"), exist_ok=True)
                target_path = os.path.join("data", "videos", f"{cam_name}.mp4")
                with open(target_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
            elif existing_choice and existing_choice != "-- None (Upload file above) --":
                target_path = existing_choice

            if not target_path or not os.path.exists(target_path):
                st.error("Please upload an .mp4 file or choose an existing video.")
            else:
                label_frames = "all frames" if max_frames_to_run == 0 else f"{max_frames_to_run} frames"
                with st.spinner(f"Processing {cam_name} with YOLOv11n-pose + ByteTrack ({label_frames})..."):
                    cmd = [
                        sys.executable,
                        "1_ingestion/ingest_video.py",
                        "--video",
                        target_path,
                        "--cam_id",
                        cam_name,
                        "--max-frames",
                        str(max_frames_to_run),
                        "--start-frame",
                        str(start_f),
                    ]
                    if interactive_cal:
                        cmd.append("--interactive")

                    res = subprocess.run(cmd, capture_output=True, text=True)
                    if res.returncode == 0:
                        # Sync UI camera, slides, and AI chat immediately to the newly ingested video
                        st.session_state["pending_select_cam"] = cam_name
                        st.session_state["rag_chat_history"] = []
                        st.session_state.pop("last_rag_result", None)
                        st.session_state[f"frame_pos_{cam_name}"] = 0
                        st.success(f"Video {target_path} processed into '{cam_name}'! Syncing dashboard & AI...")
                        st.rerun()
                    else:
                        st.error(f"Ingestion failed:\n{res.stderr or res.stdout}")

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
    kpi_cards_component.render_kpi_cards(kpis)

    st.markdown("<div style='margin-bottom: 20px;'></div>", unsafe_allow_html=True)

    split_frames = _discover_split_frames(active_cam, df_filtered, time_range)
    slide_frames = _sample_slide_frames(split_frames, target_slides=30)
    selected_frame = None
    df_frame = pd.DataFrame()

    if slide_frames:
        frame_cam = slide_frames[0]["camera_id"]
        pos_key = f"frame_pos_{frame_cam}"
        max_pos = len(slide_frames) - 1
        cur_pos = int(st.session_state.get(pos_key, 0))
        st.session_state[pos_key] = min(max(cur_pos, 0), max_pos)
        selected_frame = slide_frames[st.session_state[pos_key]]
        df_frame = _slice_frame_detections(df_filtered, selected_frame)

    col_left, col_right = st.columns([1, 1], gap="medium")
    with col_left:
        cctv_viewer_component.render_cctv_viewer(
            camera_id=active_cam,
            df_filtered=df_filtered,
            mode=mode,
            selected_frame=selected_frame,
            df_frame=df_frame,
        )
    with col_right:
        heatmap_component.render_congestion_heatmap(
            df_filtered=df_filtered,
            colormap=colormap,
            zones_cfg=zones_cfg,
            camera_id=active_cam,
            selected_frame=selected_frame,
            df_frame=df_frame,
        )

    # Horizontal clickable mini-slides right below the CCTV Preview + Heatmap row
    if slide_frames:
        frame_cam = slide_frames[0]["camera_id"]
        pos_key = f"frame_pos_{frame_cam}"
        active_pos = int(st.session_state.get(pos_key, 0))

        def _select_slide(idx: int, key: str = pos_key) -> None:
            st.session_state[key] = idx

        with st.container(border=True):
            st.markdown(
                f"""
                <div id="slide-strip-anchor" style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-family: Arial, Helvetica, sans-serif;">
                    <div style="font-size: 0.95rem; font-weight: 700; color: #c9d1d9;">
                        🎞️ Video Frame Slides ({len(slide_frames)} Slides · {len(split_frames)} Total Frames)
                    </div>
                    <div style="background: #1c2738; border: 1px solid #388bfd; border-radius: 999px; padding: 2px 10px; font-size: 0.72rem; color: #58a6ff; font-family: 'Courier New', Courier, monospace;">
                        CLICK ANY SLIDE TO SYNC PREVIEW &amp; HEATMAP
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            slide_cols = st.columns(len(slide_frames))
            for idx, slide in enumerate(slide_frames):
                is_active = idx == active_pos
                border_col = "#00e5ff" if is_active else "#30363d"
                badge_col = "#00e5ff" if is_active else "#8b949e"
                with slide_cols[idx]:
                    st.markdown(
                        f'<div style="background: #161b22; border: 1px solid {border_col}; border-radius: 10px; padding: 4px 6px; margin-bottom: 4px; text-align: center; font-size: 0.68rem; color: {badge_col}; font-family: \'Courier New\', Courier, monospace;">'
                        f'{"● " if is_active else ""}#{slide["frame_idx"]} · {slide["timestamp_sec"]:.2f}s'
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    if os.path.exists(slide["path"]):
                        st.image(slide["path"], use_container_width=True)
                    st.button(
                        "Active" if is_active else f"Slide {idx + 1}",
                        key=f"slide_btn_{frame_cam}_{idx}",
                        type="primary" if is_active else "secondary",
                        on_click=_select_slide,
                        args=(idx,),
                        use_container_width=True,
                    )

    zone_chart_component.render_zone_congestion_analysis(
        df_filtered=df_filtered,
        df_zone_metrics=df_zone_metrics,
    )

    diag = get_data_provenance_summary()
    query_panel_component.render_query_panel(
        camera_id=active_cam,
        time_range=time_range,
        db_total_records=diag.get("total_records", 0),
        active_det_count=len(df_filtered) if df_filtered is not None else 0,
    )

    st.markdown(
        """
        <div style="border-top: 1px solid #30363d; margin-top: 40px; padding: 20px 0; font-size: 0.75rem; color: #8b949e; display: flex; justify-content: space-between; align-items: center;">
            <div>
                <strong>Campus Vision AI</strong> | HackAP Problem Track 5 | Model: YOLOv11n-pose + ByteTrack + Metric Homography
            </div>
            <div style="font-family: 'Courier New', Courier, monospace;">
                DATABASE: SQLite3 (WAL Mode) | RAG: Local Ollama (qwen2.5:7b)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
