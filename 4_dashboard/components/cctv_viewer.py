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
    """Return (image_path, caption_source) from camera frames, DB crops, or fallback preview assets."""
    # Check for direct camera full-frame captures
    for cand in [
        f"data/frames/{camera_id}_frame.jpg",
        f"assets/images/{camera_id}_frame.jpg",
        f"data/calibration_{camera_id}_preview.jpg",
    ]:
        if os.path.exists(cand) and os.path.getsize(cand) > 1000:
            return cand, "Surveillance Frame Feed"

    if df_filtered is not None and not df_filtered.empty and "crop_path" in df_filtered.columns:
        subset = df_filtered
        if camera_id != "ALL" and "camera_id" in subset.columns:
            cam_rows = subset[subset["camera_id"] == camera_id]
            if not cam_rows.empty:
                subset = cam_rows
        for raw_p in reversed(subset["crop_path"].dropna().tolist()):
            norm_p = str(raw_p).replace("\\", "/")
            if os.path.exists(norm_p) and os.path.getsize(norm_p) > 400:
                return norm_p, "Latest Tracked Crop"

    # Fallback to assets/images/cam_01_frame.jpg or cam_02_frame.jpg if present
    fallback = (
        "assets/images/cam_02_frame.jpg"
        if "02" in str(camera_id)
        else "assets/images/cam_01_frame.jpg"
    )
    if os.path.exists(fallback):
        return fallback, "Reference Camera Frame"
    return None, "Unavailable"


def render_cctv_viewer(
    camera_id: str,
    df_filtered: pd.DataFrame,
    mode: str = "Historical Archive (.mp4 / DB)",
) -> None:
    """Render the CCTV viewport and Schema-A occlusion telemetry."""
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <div style="font-size: 1.1rem; font-weight: 600; color: #c9d1d9;">
                📹 CCTV Video Telemetry Preview
            </div>
            <div style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 2px 8px; font-size: 0.72rem; color: #58a6ff; font-family: monospace;">
                LAB-CLAHE + POSE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_cam = (
        camera_id
        if camera_id != "ALL"
        else (
            str(df_filtered["camera_id"].iloc[0])
            if df_filtered is not None and not df_filtered.empty and "camera_id" in df_filtered.columns
            else "ALL"
        )
    )

    img_path, img_source = _resolve_preview_image(active_cam, df_filtered)

    if img_path:
        try:
            st.image(Image.open(img_path), caption=f"{img_source}: {img_path}", use_container_width=True)
        except Exception as exc:
            st.error(f"Error loading preview image: {exc}")
    else:
        st.markdown(
            """
            <div style="background: #161b22; border: 2px dashed #30363d; border-radius: 8px; padding: 50px 20px; text-align: center; color: #8b949e;">
                <div style="font-size: 2rem; margin-bottom: 10px;">📷</div>
                <div style="font-size: 1rem; font-weight: 600; color: #c9d1d9;">No CCTV Frame Available</div>
                <div style="font-size: 0.82rem;">Run <code>2_cv_engine/tracker_pipeline.py</code> to generate tracked crops.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    cam_det_count = 0
    avg_spd_str = "N/A"
    if df_filtered is not None and not df_filtered.empty:
        cam_slice = (
            df_filtered[df_filtered["camera_id"] == active_cam]
            if active_cam != "ALL" and "camera_id" in df_filtered.columns
            else df_filtered
        )
        cam_det_count = len(cam_slice)
        if "speed_mps" in cam_slice.columns and not cam_slice["speed_mps"].dropna().empty:
            avg_spd_str = f"{cam_slice['speed_mps'].dropna().mean():.2f} m/s"

    rec_status = "● LIVE STREAM" if "Live" in mode else "● DVR ARCHIVE"
    status_color = "#ffd600" if "Live" in mode else "#00e676"

    st.markdown(
        f"""
        <div style="background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 10px 14px; margin-top: 6px; font-size: 0.8rem;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                <span style="color: {status_color}; font-weight: 600; font-family: monospace;">{rec_status}</span>
                <span style="color: #00e5ff; font-family: monospace;">CHANNEL: {active_cam}</span>
            </div>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; color: #8b949e; font-size: 0.75rem;">
                <div><strong>Detector/Tracker:</strong> YOLOv11n-pose + ByteTrack</div>
                <div><strong>Preprocessing:</strong> LAB-CLAHE (L-channel)</div>
                <div><strong>Detections in Window:</strong> <span style="color: #00e676;">{cam_det_count}</span></div>
                <div><strong>Mean Walking Speed:</strong> <span style="color: #58a6ff;">{avg_spd_str}</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df_filtered is not None and not df_filtered.empty and "is_occluded" in df_filtered.columns:
        occ_series = df_filtered["is_occluded"].fillna(0).astype(int)
        clear_c = int((occ_series == 0).sum())
        occl_c = int((occ_series == 1).sum())
        st.markdown(
            f"""
            <div style="display: flex; gap: 8px; margin-top: 8px; font-size: 0.72rem;">
                <span style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 3px 8px; color: #00e676;">
                    Ankles Visible (is_occluded=0): {clear_c}
                </span>
                <span style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 3px 8px; color: #ff9100;">
                    Torso-Extrapolated / Occluded (is_occluded=1): {occl_c}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
