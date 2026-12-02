"""
4_dashboard/components/cctv_viewer.py
-------------------------------------
CCTV preview & occlusion telemetry component (Schema A).
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from PIL import Image


def _resolve_preview_image(camera_id: str, df_filtered: pd.DataFrame) -> tuple[str | None, str]:
    """Return (image_path, caption_source) from active camera frames or DB crops."""
    if df_filtered is None or df_filtered.empty:
        return None, "Unavailable"

    if camera_id and camera_id != "ALL":
        for cand in [
            f"data/frames/{camera_id}_frame.jpg",
            f"assets/images/{camera_id}_frame.jpg",
            f"data/calibration_{camera_id}_preview.jpg",
        ]:
            if os.path.exists(cand) and os.path.getsize(cand) > 1000:
                return cand, "Surveillance Frame Feed"

    if "crop_path" in df_filtered.columns:
        subset = df_filtered
        if camera_id != "ALL" and "camera_id" in subset.columns:
            cam_rows = subset[subset["camera_id"] == camera_id]
            if not cam_rows.empty:
                subset = cam_rows
        for raw_p in reversed(subset["crop_path"].dropna().tolist()):
            norm_p = str(raw_p).replace("\\", "/")
            if os.path.exists(norm_p) and os.path.getsize(norm_p) > 400:
                return norm_p, "Latest Tracked Crop"

    return None, "Unavailable"


def render_cctv_viewer(
    camera_id: str,
    df_filtered: pd.DataFrame,
    mode: str = "Historical Archive (.mp4 / DB)",
    selected_frame: dict | None = None,
    df_frame: pd.DataFrame | None = None,
) -> None:
    """Render the CCTV viewport and Schema-A occlusion telemetry."""
    frame_badge = (
        f"FRAME {selected_frame['frame_idx']} | t={selected_frame['timestamp_sec']:.2f}s"
        if selected_frame
        else "LAB-CLAHE + POSE"
    )
    st.markdown(
        f"""
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; font-family: Arial, Helvetica, sans-serif;">
            <div style="font-size: 1.1rem; font-weight: 600; color: #c9d1d9;">
                CCTV Video Frame Preview
            </div>
            <div style="background: #21262d; border: 1px solid #30363d; border-radius: 999px; padding: 2px 10px; font-size: 0.72rem; color: #58a6ff; font-family: 'Courier New', Courier, monospace;">
                {frame_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_cam = (
        str(selected_frame["camera_id"])
        if selected_frame and selected_frame.get("camera_id")
        else (
            camera_id
            if camera_id != "ALL"
            else (
                str(df_filtered["camera_id"].iloc[0])
                if df_filtered is not None and not df_filtered.empty and "camera_id" in df_filtered.columns
                else "NONE"
            )
        )
    )

    if selected_frame and selected_frame.get("path") and os.path.exists(selected_frame["path"]):
        img_path = selected_frame["path"]
        img_caption = (
            f"Frame {selected_frame['frame_idx']} (t={selected_frame['timestamp_sec']:.3f}s): {img_path}"
        )
    else:
        img_path, img_source = _resolve_preview_image(active_cam, df_filtered)
        img_caption = f"{img_source}: {img_path}" if img_path else ""

    if img_path:
        try:
            st.image(Image.open(img_path), caption=img_caption, use_container_width=True)
        except Exception as exc:
            st.error(f"Error loading preview image: {exc}")
    else:
        st.markdown(
            """
            <div style="background: #161b22; border: 1px dashed #30363d; border-radius: 14px; padding: 54px 20px; text-align: center; color: #8b949e; font-family: Arial, Helvetica, sans-serif;">
                <div style="display: inline-block; background: #21262d; border: 1px solid #30363d; border-radius: 999px; padding: 4px 12px; font-size: 0.72rem; color: #58a6ff; font-family: 'Courier New', Courier, monospace; margin-bottom: 12px;">
                    NO VIDEO FEED
                </div>
                <div style="font-size: 1rem; font-weight: 600; color: #c9d1d9; margin-bottom: 4px;">No CCTV Frame Available</div>
                <div style="font-size: 0.82rem;">Insert an .mp4 video in the sidebar to process detections and display telemetry.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    telemetry_df = df_frame if selected_frame is not None else df_filtered
    det_label = "Detections on Frame" if selected_frame is not None else "Detections in Window"

    cam_det_count = 0
    avg_spd_str = "N/A"
    if telemetry_df is not None and not telemetry_df.empty:
        cam_slice = (
            telemetry_df[telemetry_df["camera_id"] == active_cam]
            if selected_frame is None and active_cam not in ("ALL", "NONE") and "camera_id" in telemetry_df.columns
            else telemetry_df
        )
        cam_det_count = len(cam_slice)
        if "speed_mps" in cam_slice.columns and not cam_slice["speed_mps"].dropna().empty:
            avg_spd_str = f"{cam_slice['speed_mps'].dropna().mean():.2f} m/s"

    rec_status = "LIVE STREAM" if "Live" in mode else "SPLIT FRAME VIEW" if selected_frame else "DVR ARCHIVE"
    status_color = "#ffd600" if "Live" in mode else "#00e676"

    st.markdown(
        f"""
        <div style="background: #161b22; border: 1px solid #30363d; border-radius: 14px; padding: 12px 16px; margin-top: 8px; font-size: 0.8rem; font-family: Arial, Helvetica, sans-serif;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="color: {status_color}; font-weight: 600; font-family: 'Courier New', Courier, monospace; display: inline-flex; align-items: center; gap: 6px;">
                    <span style="width: 7px; height: 7px; border-radius: 999px; background: {status_color}; display: inline-block;"></span>
                    {rec_status}
                </span>
                <span style="color: #00e5ff; font-family: 'Courier New', Courier, monospace;">CHANNEL: {active_cam}</span>
            </div>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; color: #8b949e; font-size: 0.75rem;">
                <div><strong>Detector/Tracker:</strong> YOLOv11n-pose + ByteTrack</div>
                <div><strong>Preprocessing:</strong> LAB-CLAHE (L-channel)</div>
                <div><strong>{det_label}:</strong> <span style="color: #00e676;">{cam_det_count}</span></div>
                <div><strong>Mean Walking Speed:</strong> <span style="color: #58a6ff;">{avg_spd_str}</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if telemetry_df is not None and not telemetry_df.empty and "is_occluded" in telemetry_df.columns:
        occ_series = telemetry_df["is_occluded"].fillna(0).astype(int)
        clear_c = int((occ_series == 0).sum())
        occl_c = int((occ_series == 1).sum())
        st.markdown(
            f"""
            <div style="display: flex; gap: 8px; margin-top: 8px; font-size: 0.72rem; font-family: Arial, Helvetica, sans-serif;">
                <span style="background: #21262d; border: 1px solid #30363d; border-radius: 999px; padding: 3px 10px; color: #00e676;">
                    Ankles Visible (is_occluded=0): {clear_c}
                </span>
                <span style="background: #21262d; border: 1px solid #30363d; border-radius: 999px; padding: 3px 10px; color: #ff9100;">
                    Torso-Extrapolated / Occluded (is_occluded=1): {occl_c}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
