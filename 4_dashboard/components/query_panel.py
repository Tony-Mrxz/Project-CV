"""
Campus Vision AI - Grounded Natural-Language Query Panel & Visual Evidence Gallery
Integrates with ask_campus_ai from 3_rag_backend to deliver factual, database-grounded
answers and presents an operator visual evidence crop gallery.
"""

import os
import streamlit as st
from PIL import Image
from typing import Dict, Any, List, Optional
import importlib

# Safely import ask_campus_ai from 3_rag_backend dynamically
try:
    rag_module = importlib.import_module("3_rag_backend.query_engine")
    ask_campus_ai = rag_module.ask_campus_ai
except Exception as e:
    # Safe fallback if import issue occurs
    def ask_campus_ai(query, **kwargs):
        return {
            "answer": f"Integration error: unable to load query_engine module: {e}",
            "metrics": {},
            "evidence": [],
            "grounding_status": "IMPORT_ERROR",
            "backend_mode": "FALLBACK",
            "error": str(e)
        }

def render_query_panel(
    camera_id: str,
    time_range: tuple
) -> None:
    """
    Renders the AI Surveillance Query Interface with preset quick questions,
    grounded responses, and horizontal visual evidence gallery.
    """
    st.markdown(
        """
        <div style="border-top: 1px solid #30363d; padding-top: 20px; margin-top: 25px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <div style="font-size: 1.25rem; font-weight: 700; color: #c9d1d9;">
                    🤖 Grounded Campus Surveillance AI Query Engine
                </div>
                <div style="background: #1c2738; border: 1px solid #1f6feb; border-radius: 4px; padding: 3px 10px; font-size: 0.72rem; color: #58a6ff; font-family: monospace;">
                    RAG VERIFIED GROUNDING
                </div>
            </div>
            <div style="font-size: 0.82rem; color: #8b949e; margin-bottom: 14px;">
                Ask surveillance-related questions regarding footfall, congestion patterns, bottleneck intersections, and transit delays.
                Answers are deterministically computed and cross-verified against SQLite records.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Preset Quick-Query Buttons
    st.markdown("<div style='font-size: 0.8rem; font-weight: 600; color: #8b949e; margin-bottom: 6px;'>QUICK SURVEILLANCE QUERIES:</div>", unsafe_allow_html=True)
    
    preset_questions = [
        "Which hallway intersection had the worst crowding during the 1:00 PM break, and what was the average transit delay?",
        "Which zone experienced the highest congestion?",
        "What was the peak footfall during the selected time?",
        "Which camera recorded the highest crowd density?",
        "Which area experienced the maximum transit delay?"
    ]

    # Render preset buttons in 2 columns
    p_col1, p_col2 = st.columns(2)
    selected_preset = None

    with p_col1:
        if st.button(f"📌 {preset_questions[0]}", key="btn_q0", use_container_width=True):
            selected_preset = preset_questions[0]
        if st.button(f"📌 {preset_questions[1]}", key="btn_q1", use_container_width=True):
            selected_preset = preset_questions[1]
        if st.button(f"📌 {preset_questions[2]}", key="btn_q2", use_container_width=True):
            selected_preset = preset_questions[2]

    with p_col2:
        if st.button(f"📌 {preset_questions[3]}", key="btn_q3", use_container_width=True):
            selected_preset = preset_questions[3]
        if st.button(f"📌 {preset_questions[4]}", key="btn_q4", use_container_width=True):
            selected_preset = preset_questions[4]

    # Query Input Area
    # Store query in session state for seamless updates
    if "current_ai_query" not in st.session_state:
        st.session_state.current_ai_query = preset_questions[0]

    if selected_preset:
        st.session_state.current_ai_query = selected_preset

    # Form with text input and submit
    with st.form("surveillance_ai_query_form", clear_on_submit=False):
        user_query = st.text_input(
            "Natural Language Surveillance Inquiry",
            value=st.session_state.current_ai_query,
            placeholder="e.g. Which zone experienced the worst congestion and longest delays?"
        )
        col_btn, col_info = st.columns([1, 4])
        with col_btn:
            submitted = st.form_submit_button("🔍 Run Analysis", use_container_width=True)
        with col_info:
            st.caption("🔒 All queries are processed with strict zero-hallucination database constraint checking.")

    # Execute query when submitted or when preset selected
    # Also automatically run on first load to showcase the 1:00 PM break answer!
    active_query_to_run = user_query if submitted else st.session_state.current_ai_query

    if active_query_to_run:
        with st.spinner("Analyzing surveillance telemetry and spatial records..."):
            res = ask_campus_ai(
                active_query_to_run,
                camera_filter=camera_id,
                time_range=time_range
            )

        # Render Response Box
        grounding_badge = "● DB VERIFIED GROUNDING" if res.get("grounding_status") == "VERIFIED_DB_GROUNDED" else "⚠️ UNVERIFIED"
        backend_name = "Deterministic Analytical SQL Engine" if res.get("backend_mode") == "ANALYTICAL_GROUNDED_RAG" else "LLM Context-Augmented RAG"

        st.markdown(
            f"""
            <div style="background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 18px; margin-top: 15px; box-shadow: 0 4px 14px rgba(0,0,0,0.4);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid #21262d; padding-bottom: 8px;">
                    <div style="font-size: 0.88rem; font-weight: 700; color: #00e5ff;">
                        💡 AI SURVEILLANCE FINDINGS
                    </div>
                    <div style="display: flex; gap: 8px;">
                        <span style="background: #1b2f27; border: 1px solid #238636; border-radius: 4px; padding: 2px 8px; font-size: 0.7rem; color: #3fb950; font-family: monospace;">
                            {grounding_badge}
                        </span>
                        <span style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 2px 8px; font-size: 0.7rem; color: #8b949e; font-family: monospace;">
                            {backend_name}
                        </span>
                    </div>
                </div>
                <div style="font-size: 0.95rem; line-height: 1.6; color: #e6edf3; margin-bottom: 12px;">
                    {res.get('answer', 'No response generated.')}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Render Metric Badges
        metrics = res.get("metrics", {})
        if metrics:
            m_cols = st.columns(len(metrics))
            for i, (k, v) in enumerate(metrics.items()):
                with m_cols[i % len(m_cols)]:
                    val_display = f"{v:.1f}" if isinstance(v, float) else str(v)
                    lbl_display = k.replace("_", " ").title()
                    st.metric(label=lbl_display, value=val_display)

        # PART 8: VISUAL EVIDENCE GALLERY
        render_visual_evidence_gallery(res.get("evidence", []))

def render_visual_evidence_gallery(evidence_list: List[Dict[str, Any]]) -> None:
    """
    Renders the horizontal visual evidence gallery displaying cropped CCTV images,
    camera IDs, timestamps, and bounding box telemetry.
    """
    st.markdown(
        """
        <div style="margin-top: 25px; margin-bottom: 10px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div style="font-size: 1.1rem; font-weight: 600; color: #c9d1d9;">
                    📸 Visual Forensic Evidence Gallery
                </div>
                <div style="font-size: 0.75rem; color: #8b949e;">
                    CCTV Detections Backing AI Findings
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if not evidence_list:
        st.markdown(
            """
            <div style="background: #161b22; border: 1px dashed #30363d; border-radius: 6px; padding: 20px; text-align: center; color: #8b949e; font-size: 0.85rem;">
                No visual evidence crops available for this query scope. Ensure crop paths are configured in the detection database.
            </div>
            """,
            unsafe_allow_html=True
        )
        return

    # Render evidence cards horizontally using st.columns
    cols = st.columns(len(evidence_list))

    for idx, ev in enumerate(evidence_list):
        with cols[idx]:
            crop_path = ev.get("crop_path")
            cam_id = ev.get("camera_id", "CAM_01")
            ts_str = ev.get("timestamp_iso", "")
            ts_display = ts_str.split("T")[-1] if "T" in ts_str else f"{ev.get('timestamp_sec', 0)}s"
            bbox_str = ev.get("bbox_str", "N/A")
            zone = ev.get("zone", "Campus")
            occl = ev.get("occlusion_level", "None")
            delay = ev.get("transit_delay_sec", 0.0)

            # Card Header
            st.markdown(
                f"""
                <div style="background: #161b22; border: 1px solid #30363d; border-top: 2px solid #00e5ff; border-radius: 6px; padding: 8px; margin-bottom: 4px;">
                    <div style="font-size: 0.72rem; color: #00e5ff; font-weight: 600; font-family: monospace;">
                        {cam_id}
                    </div>
                    <div style="font-size: 0.68rem; color: #8b949e;">
                        TIME: {ts_display} | {zone}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Display Image Crop safely
            if crop_path and os.path.exists(crop_path):
                try:
                    img = Image.open(crop_path)
                    st.image(img, use_container_width=True)
                except Exception as e:
                    st.caption(f"Error loading crop: {e}")
            else:
                # Fallback placeholder if file missing
                st.markdown(
                    """
                    <div style="background: #21262d; border-radius: 4px; height: 140px; display: flex; align-items: center; justify-content: center; color: #8b949e; font-size: 0.75rem;">
                        [Crop Unavailable]
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # Card Footer with Bounding Box and Occlusion Info
            occl_color = "#00e676" if occl == "None" else "#ff9100"
            st.markdown(
                f"""
                <div style="background: #161b22; border: 1px solid #30363d; border-radius: 4px; padding: 6px; font-size: 0.68rem; color: #8b949e; margin-top: 4px;">
                    <div><strong>BBox:</strong> <code>{bbox_str}</code></div>
                    <div><strong>Delay:</strong> <span style="color: #ff9100;">{delay:.1f}s</span></div>
                    <div><strong>Occlusion:</strong> <span style="color: {occl_color};">{occl}</span></div>
                </div>
                """,
                unsafe_allow_html=True
            )
