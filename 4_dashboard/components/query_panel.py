"""
4_dashboard/components/query_panel.py
-------------------------------------
Natural-Language Query Panel & Visual Evidence Gallery (Schema A + Ollama RAG).
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Dict, List

import streamlit as st
from PIL import Image

from utils.analytics import format_bbox_json
from utils.database import DEFAULT_DB_PATH

try:
    _rag_module = importlib.import_module("3_rag_backend.query_engine")
    ask_campus_ai = _rag_module.ask_campus_ai
except Exception as exc:  # pragma: no cover

    def ask_campus_ai(user_question, **kwargs):
        return {
            "answer": f"Integration error loading 3_rag_backend.query_engine: {exc}",
            "sql": "",
            "grounding_status": "IMPORT_ERROR",
            "backend_mode": "FALLBACK",
            "evidence": [],
        }


def render_query_panel(camera_id: str, time_range: tuple) -> None:
    """Render the Ollama Text-to-SQL query panel and visual evidence gallery."""
    st.markdown(
        """
        <div style="border-top: 1px solid #30363d; padding-top: 20px; margin-top: 25px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <div style="font-size: 1.25rem; font-weight: 700; color: #c9d1d9;">
                    🤖 Grounded Campus Surveillance AI Query Engine
                </div>
                <div style="background: #1c2738; border: 1px solid #1f6feb; border-radius: 4px; padding: 3px 10px; font-size: 0.72rem; color: #58a6ff; font-family: monospace;">
                    OLLAMA TEXT-TO-SQL (ZERO HALLUCINATION)
                </div>
            </div>
            <div style="font-size: 0.82rem; color: #8b949e; margin-bottom: 14px;">
                Ask natural-language questions over <code>detections</code> and <code>zone_metrics</code>.
                Local Ollama generates read-only <code>SELECT</code> SQL and cites verified visual evidence.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    preset_questions = [
        "Which zone had the worst crowding and highest transit delay?",
        "Which camera recorded the highest crowd density?",
        "Show occluded pedestrian detections and their zones.",
        "What is the average walking speed per zone?",
    ]

    p_col1, p_col2 = st.columns(2)
    selected_preset = None
    with p_col1:
        if st.button(f"📌 {preset_questions[0]}", key="btn_q0", use_container_width=True):
            selected_preset = preset_questions[0]
        if st.button(f"📌 {preset_questions[1]}", key="btn_q1", use_container_width=True):
            selected_preset = preset_questions[1]
    with p_col2:
        if st.button(f"📌 {preset_questions[2]}", key="btn_q2", use_container_width=True):
            selected_preset = preset_questions[2]
        if st.button(f"📌 {preset_questions[3]}", key="btn_q3", use_container_width=True):
            selected_preset = preset_questions[3]

    if "current_ai_query" not in st.session_state:
        st.session_state.current_ai_query = preset_questions[0]
    if selected_preset:
        st.session_state.current_ai_query = selected_preset

    with st.form("surveillance_ai_query_form", clear_on_submit=False):
        user_query = st.text_input(
            "Natural Language Surveillance Inquiry",
            value=st.session_state.current_ai_query,
            placeholder="e.g. Which zone had the slowest walking speed?",
        )
        col_btn, col_info = st.columns([1, 4])
        with col_btn:
            submitted = st.form_submit_button("🔍 Run Analysis", use_container_width=True)
        with col_info:
            st.caption("🔒 Enforces read-only SQLite SELECT queries with deterministic 0-row fallback.")

    if submitted or selected_preset:
        active_query = selected_preset or user_query
        st.session_state.current_ai_query = active_query
        with st.spinner("Generating read-only SQL via local Ollama and verifying against SQLite..."):
            st.session_state.last_rag_result = ask_campus_ai(
                active_query,
                db_path=DEFAULT_DB_PATH,
                camera_filter=camera_id,
                time_range=time_range,
            )

    res = st.session_state.get("last_rag_result")
    if not res:
        st.info("Click a quick query or press **Run Analysis** to query the local Ollama Text-to-SQL engine.")
        return

    status = res.get("grounding_status", "UNKNOWN")
    if status == "VERIFIED_DB_GROUNDED":
        grounding_badge = "● DB VERIFIED GROUNDING"
        badge_color = "#3fb950"
    elif status == "NO_DATA_MATCH":
        grounding_badge = "● ZERO-ROW FALLBACK"
        badge_color = "#ffd600"
    else:
        grounding_badge = f"⚠️ {status}"
        badge_color = "#ff7b72"

    st.markdown(
        f"""
        <div style="background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 18px; margin-top: 15px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; border-bottom: 1px solid #21262d; padding-bottom: 8px;">
                <div style="font-size: 0.88rem; font-weight: 700; color: #00e5ff;">
                    💡 AI SURVEILLANCE FINDINGS
                </div>
                <div style="display: flex; gap: 8px;">
                    <span style="background: #1b2f27; border: 1px solid {badge_color}; border-radius: 4px; padding: 2px 8px; font-size: 0.7rem; color: {badge_color}; font-family: monospace;">
                        {grounding_badge}
                    </span>
                    <span style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 2px 8px; font-size: 0.7rem; color: #8b949e; font-family: monospace;">
                        {res.get("backend_mode", "OLLAMA_TEXT_TO_SQL")}
                    </span>
                </div>
            </div>
            <div style="font-size: 0.95rem; line-height: 1.6; color: #e6edf3;">
                {res.get("answer", "No response generated.")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if res.get("sql"):
        with st.expander("Generated SQLite Query", expanded=False):
            st.code(res["sql"], language="sql")

    render_visual_evidence_gallery(res.get("evidence", []))


def render_visual_evidence_gallery(evidence_list: List[Dict[str, Any]]) -> None:
    """Render cropped CCTV evidence cards backed by `[camera_id, timestamp_sec, bbox_json, crop_path]`."""
    st.markdown(
        """
        <div style="margin-top: 25px; margin-bottom: 10px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div style="font-size: 1.1rem; font-weight: 600; color: #c9d1d9;">
                    📸 Visual Forensic Evidence Gallery
                </div>
                <div style="font-size: 0.75rem; color: #8b949e;">
                    Verified [Camera_ID, Timestamp, Bounding Box / Crop]
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not evidence_list:
        st.markdown(
            """
            <div style="background: #161b22; border: 1px dashed #30363d; border-radius: 6px; padding: 20px; text-align: center; color: #8b949e; font-size: 0.85rem;">
                No visual evidence crops returned for this query.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    cols = st.columns(len(evidence_list))
    for idx, ev in enumerate(evidence_list):
        with cols[idx]:
            crop_path = ev.get("crop_path")
            if isinstance(crop_path, str):
                crop_path = crop_path.replace("\\", "/")
            cam_id = ev.get("camera_id") or "N/A"
            ts_val = ev.get("timestamp_sec")
            ts_display = f"{float(ts_val):.2f}s" if ts_val is not None else "N/A"
            zone_id = ev.get("zone_id") or "Unassigned"
            bbox_str = format_bbox_json(ev.get("bbox_json"))

            st.markdown(
                f"""
                <div style="background: #161b22; border: 1px solid #30363d; border-top: 2px solid #00e5ff; border-radius: 6px; padding: 8px; margin-bottom: 4px;">
                    <div style="font-size: 0.72rem; color: #00e5ff; font-weight: 600; font-family: monospace;">
                        {cam_id}
                    </div>
                    <div style="font-size: 0.68rem; color: #8b949e;">
                        t={ts_display} | {zone_id}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if crop_path and os.path.exists(crop_path):
                try:
                    st.image(Image.open(crop_path), use_container_width=True)
                except Exception as exc:
                    st.caption(f"Crop error: {exc}")
            else:
                st.markdown(
                    """
                    <div style="background: #21262d; border-radius: 4px; height: 120px; display: flex; align-items: center; justify-content: center; color: #8b949e; font-size: 0.75rem;">
                        [Crop Unavailable]
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div style="background: #161b22; border: 1px solid #30363d; border-radius: 4px; padding: 6px; font-size: 0.68rem; color: #8b949e; margin-top: 4px;">
                    <div><strong>BBox:</strong> <code>{bbox_str}</code></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
