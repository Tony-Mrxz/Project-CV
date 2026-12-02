"""
4_dashboard/components/query_panel.py
-------------------------------------
Conversational AI Chat UI & Visual Evidence Gallery (Schema A + Ollama RAG).
Automatically syncs and resets chat context whenever the active video/camera
or underlying database record count changes.
"""

from __future__ import annotations

import html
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


def _run_chat_turn(question: str, camera_id: str, time_range: tuple) -> None:
    """Execute a grounded Ollama query and append turn to chat history."""
    clean_q = question.strip()
    if not clean_q:
        return

    with st.spinner(f"Querying {camera_id} telemetry via local Ollama..."):
        res = ask_campus_ai(
            clean_q,
            db_path=DEFAULT_DB_PATH,
            camera_filter=camera_id,
            time_range=time_range,
        )

    history = st.session_state.setdefault("rag_chat_history", [])
    history.append({"question": clean_q, "response": res})
    st.session_state["last_rag_result"] = res


def render_query_panel(
    camera_id: str,
    time_range: tuple,
    db_total_records: int = 0,
    active_det_count: int = 0,
) -> None:
    """Render the synced conversational AI Chat UI and visual evidence gallery."""
    # Automatically clear stale chat history whenever active video/camera/DB changes
    scope_sig = (camera_id, round(float(time_range[0]), 2), round(float(time_range[1]), 2), int(db_total_records))
    if st.session_state.get("rag_scope_sig") != scope_sig:
        st.session_state["rag_scope_sig"] = scope_sig
        st.session_state["rag_chat_history"] = []
        st.session_state.pop("last_rag_result", None)

    scope_label = f"{camera_id} ({active_det_count} detections · {time_range[0]:.1f}s–{time_range[1]:.1f}s)"

    st.markdown(
        f"""
        <div style="border-top: 1px solid #30363d; padding-top: 22px; margin-top: 26px; font-family: Arial, Helvetica, sans-serif;">
            <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px;">
                <div style="font-size: 1.25rem; font-weight: 700; color: #c9d1d9;">
                    🤖 Grounded Campus Surveillance AI Assistant
                </div>
                <div style="display: flex; gap: 8px; flex-wrap: wrap;">
                    <span style="background: #122822; border: 1px solid #00e676; border-radius: 999px; padding: 3px 12px; font-size: 0.72rem; color: #00e676; font-family: 'Courier New', Courier, monospace;">
                        ● SYNCED TO: {html.escape(scope_label)}
                    </span>
                    <span style="background: #1c2738; border: 1px solid #1f6feb; border-radius: 999px; padding: 3px 12px; font-size: 0.72rem; color: #58a6ff; font-family: 'Courier New', Courier, monospace;">
                        OLLAMA TEXT-TO-SQL · ZERO HALLUCINATION
                    </span>
                </div>
            </div>
            <div style="font-size: 0.82rem; color: #8b949e; margin-bottom: 14px;">
                Ask questions about the active video feed. Queries execute strictly inside the synced camera &amp; time window and cite verified evidence crops.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Starter prompt chips for one-click queries
    quick_prompts = [
        "Which zone had the highest footfall and crowding?",
        "What is the average walking speed per zone?",
        "How many occluded pedestrian detections were found?",
        "Show the slowest detections with timestamps.",
    ]
    chip_cols = st.columns(len(quick_prompts))
    clicked_prompt = None
    for idx, prompt_txt in enumerate(quick_prompts):
        with chip_cols[idx]:
            if st.button(f"✨ {prompt_txt}", key=f"ai_chip_{idx}", use_container_width=True):
                clicked_prompt = prompt_txt

    if clicked_prompt:
        _run_chat_turn(clicked_prompt, camera_id=camera_id, time_range=time_range)

    # Chat message timeline container
    history: List[Dict[str, Any]] = st.session_state.get("rag_chat_history", [])
    with st.container(border=True):
        if not history:
            st.markdown(
                f"""
                <div style="padding: 22px 16px; text-align: center; color: #8b949e; font-size: 0.85rem; font-family: Arial, Helvetica, sans-serif;">
                    <div style="font-size: 1.05rem; font-weight: 600; color: #c9d1d9; margin-bottom: 6px;">
                        Ready to Analyze <span style="color: #00e5ff;">{html.escape(camera_id)}</span>
                    </div>
                    Click a quick prompt above or ask your own question below.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            for turn_idx, turn in enumerate(history):
                q_safe = html.escape(turn["question"])
                res = turn["response"]
                status = res.get("grounding_status", "UNKNOWN")
                if status == "VERIFIED_DB_GROUNDED":
                    badge_txt, badge_fg, badge_bg = "DB VERIFIED GROUNDING", "#3fb950", "#1b2f27"
                elif status == "NO_DATA_MATCH":
                    badge_txt, badge_fg, badge_bg = "ZERO-ROW FALLBACK", "#ffd600", "#2e2305"
                else:
                    badge_txt, badge_fg, badge_bg = status, "#ff7b72", "#2d1419"

                # User bubble (right-aligned)
                st.markdown(
                    f"""
                    <div style="display: flex; justify-content: flex-end; margin: 8px 0 10px 0;">
                        <div style="max-width: 78%; background: linear-gradient(135deg, #1f6feb, #1b4f9c); color: #ffffff; padding: 10px 16px; border-radius: 16px 16px 4px 16px; font-size: 0.9rem; box-shadow: 0 2px 8px rgba(0,0,0,0.25);">
                            {q_safe}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Assistant bubble (left-aligned)
                ans_safe = html.escape(str(res.get("answer", "No response generated."))).replace("\n", "<br>")
                st.markdown(
                    f"""
                    <div style="background: #161b22; border: 1px solid #30363d; border-radius: 16px 16px 16px 4px; padding: 14px 18px; margin-bottom: 10px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; border-bottom: 1px solid #21262d; padding-bottom: 8px;">
                            <span style="font-size: 0.82rem; font-weight: 700; color: #00e5ff;">
                                Campus Vision AI
                            </span>
                            <span style="background: {badge_bg}; border: 1px solid {badge_fg}; border-radius: 999px; padding: 2px 10px; font-size: 0.68rem; color: {badge_fg}; font-family: 'Courier New', Courier, monospace;">
                                {badge_txt}
                            </span>
                        </div>
                        <div style="font-size: 0.93rem; line-height: 1.6; color: #e6edf3;">
                            {ans_safe}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if res.get("sql"):
                    with st.expander(f"Generated SQLite Query (Turn {turn_idx + 1})", expanded=False):
                        st.code(res["sql"], language="sql")

                evidence = res.get("evidence", [])
                if evidence or turn_idx == len(history) - 1:
                    render_visual_evidence_gallery(evidence)

    # Bottom chat input bar
    with st.form("surveillance_ai_chat_form", clear_on_submit=True):
        c_in, c_send, c_clear = st.columns([6, 1.3, 1.2], vertical_alignment="center")
        with c_in:
            user_query = st.text_input(
                "Ask Campus Vision AI",
                value="",
                label_visibility="collapsed",
                placeholder=f"Ask a question about {camera_id} footfall, zones, speeds, or occlusions...",
            )
        with c_send:
            submitted = st.form_submit_button("Send", use_container_width=True)
        with c_clear:
            cleared = st.form_submit_button("Clear Chat", use_container_width=True)

    if cleared:
        st.session_state["rag_chat_history"] = []
        st.session_state.pop("last_rag_result", None)
        st.rerun()
    elif submitted and user_query.strip():
        _run_chat_turn(user_query, camera_id=camera_id, time_range=time_range)
        st.rerun()


def render_visual_evidence_gallery(evidence_list: List[Dict[str, Any]]) -> None:
    """Render cropped CCTV evidence cards backed by `[camera_id, timestamp_sec, bbox_json, crop_path]`."""
    st.markdown(
        """
        <div style="margin-top: 12px; margin-bottom: 8px; font-family: Arial, Helvetica, sans-serif;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div style="font-size: 0.95rem; font-weight: 600; color: #c9d1d9;">
                    📸 Visual Forensic Evidence
                </div>
                <div style="font-size: 0.72rem; color: #8b949e;">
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
            <div style="background: #161b22; border: 1px dashed #30363d; border-radius: 12px; padding: 14px; text-align: center; color: #8b949e; font-size: 0.82rem; font-family: Arial, Helvetica, sans-serif;">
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
                <div style="background: #161b22; border: 1px solid #30363d; border-top: 2px solid #00e5ff; border-radius: 12px; padding: 8px 10px; margin-bottom: 6px; font-family: Arial, Helvetica, sans-serif;">
                    <div style="font-size: 0.72rem; color: #00e5ff; font-weight: 600; font-family: 'Courier New', Courier, monospace;">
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
                    <div style="background: #21262d; border-radius: 12px; height: 110px; display: flex; align-items: center; justify-content: center; color: #8b949e; font-size: 0.75rem; font-family: Arial, Helvetica, sans-serif;">
                        [Crop Unavailable]
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div style="background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 6px 8px; font-size: 0.68rem; color: #8b949e; margin-top: 4px; font-family: Arial, Helvetica, sans-serif;">
                    <div><strong>BBox:</strong> <code>{bbox_str}</code></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
