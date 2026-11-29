"""
Campus Vision AI - CCTV Frame Viewer Component
Renders the active CCTV surveillance camera viewport with bounding box annotations,
ground point projections, occlusion indicators, and camera telemetry metadata.
"""

import os
import streamlit as st
import pandas as pd
from PIL import Image
from typing import Optional, Dict, Any

def render_cctv_viewer(
    camera_id: str,
    df_filtered: pd.DataFrame,
    mode: str = "Historical DVR Archive"
) -> None:
    """
    Renders the CCTV Frame Preview in the left split-screen column.
    """
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <div style="font-size: 1.1rem; font-weight: 600; color: #c9d1d9;">
                📹 CCTV Video Telemetry Preview
            </div>
            <div style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 2px 8px; font-size: 0.72rem; color: #58a6ff; font-family: monospace;">
                STREAM PERSPECTIVE
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Resolve camera feed image
    # If specific camera selected or ALL
    active_cam = camera_id if camera_id != "ALL" else "CAM_01_DOME_70DEG"
    
    if active_cam == "CAM_02_WALL_20DEG":
        img_path = "assets/images/cam_02_frame.jpg"
        cam_meta = {"fov": "20.0°", "mount": "Wall Mount Bracket", "res": "1920x1080", "fps": "29.97"}
    else:
        img_path = "assets/images/cam_01_frame.jpg"
        cam_meta = {"fov": "70.0°", "mount": "Ceiling Dome", "res": "1920x1080", "fps": "29.97"}

    # Check image existence
    if os.path.exists(img_path):
        try:
            image = Image.open(img_path)
            # Display image
            st.image(image, use_container_width=True)
            
            # Sub-telemetry banner
            rec_status = "● REC (DVR ACTIVE)" if mode == "Historical DVR Archive" else "● STANDBY (PREVIEW FALLBACK)"
            status_color = "#00e676" if mode == "Historical DVR Archive" else "#ffd600"
            
            # Count detections for this camera in current filter
            cam_detections = len(df_filtered[df_filtered["camera_id"] == active_cam]) if not df_filtered.empty else 0
            
            st.markdown(
                f"""
                <div style="background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 10px 14px; margin-top: 6px; font-size: 0.8rem;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
                        <span style="color: {status_color}; font-weight: 600; font-family: monospace;">{rec_status}</span>
                        <span style="color: #00e5ff; font-family: monospace;">CHANNEL: {active_cam}</span>
                    </div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; color: #8b949e; font-size: 0.75rem;">
                        <div><strong>Mount:</strong> {cam_meta['mount']}</div>
                        <div><strong>Optics:</strong> {cam_meta['fov']} FOV</div>
                        <div><strong>Resolution:</strong> {cam_meta['res']}</div>
                        <div><strong>Active Targets:</strong> <span style="color: #00e676;">{cam_detections} in window</span></div>
                        <div><strong>Tracking:</strong> DeepSORT Kalman</div>
                        <div><strong>Occlusion Filter:</strong> IoU Bounding</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        except Exception as e:
            st.error(f"Error loading camera telemetry frame: {e}")
    else:
        # Clean empty state preview
        st.markdown(
            """
            <div style="background: #161b22; border: 2px dashed #30363d; border-radius: 8px; padding: 60px 20px; text-align: center; color: #8b949e;">
                <div style="font-size: 2.5rem; margin-bottom: 12px;">📷</div>
                <div style="font-size: 1.1rem; font-weight: 600; color: #c9d1d9; margin-bottom: 6px;">
                    No CCTV Video Frames Available
                </div>
                <div style="font-size: 0.85rem; max-width: 400px; margin: 0 auto;">
                    Camera stream frame buffer is currently uninitialized. Connect an RTSP camera stream or generate demonstration assets into <code>assets/images/</code>.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Occlusion status breakdown for active slice
    if not df_filtered.empty and "occlusion_level" in df_filtered.columns:
        occl_counts = df_filtered["occlusion_level"].value_counts().to_dict()
        none_c = occl_counts.get("None", 0)
        low_c = occl_counts.get("Low", 0)
        med_c = occl_counts.get("Medium", 0)
        high_c = occl_counts.get("High", 0)
        
        st.markdown(
            f"""
            <div style="display: flex; gap: 8px; margin-top: 8px; font-size: 0.72rem;">
                <span style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 3px 8px; color: #00e676;">
                    Clear: {none_c}
                </span>
                <span style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 3px 8px; color: #58a6ff;">
                    Low Occl: {low_c}
                </span>
                <span style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 3px 8px; color: #ff9100;">
                    Med Occl: {med_c}
                </span>
                <span style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 3px 8px; color: #ff1744;">
                    High Occl: {high_c}
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )
