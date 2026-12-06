"""
4_dashboard/components/kpi_cards.py
-----------------------------------
Top KPI cards component for Campus Vision AI (Schema A).
"""

from typing import Any, Dict

import streamlit as st


def render_kpi_cards(kpis: Dict[str, Any]) -> None:
    """Render 4 horizontal KPI cards from Schema-A metrics."""
    col1, col2, col3, col4 = st.columns(4)
    has_data = kpis.get("has_data", False)

    with col1:
        total_dets = kpis.get("total_footfall", 0)
        unique_tracks = kpis.get("unique_tracks", 0)
        footfall_val = f"{unique_tracks:,}" if has_data else "N/A"
        footfall_sub = f"{total_dets:,} frame detections logged" if has_data else "No records in filter"
        st.markdown(
            f"""
            <div style="background: #161b22; border: 1px solid #30363d; border-top: 3px solid #00e5ff; border-radius: 14px; padding: 14px 18px; font-family: Arial, Helvetica, sans-serif;">
                <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; margin-bottom: 6px;">
                    Unique Footfall (Pedestrians)
                </div>
                <div style="font-size: 1.85rem; font-weight: 700; color: #00e5ff; font-family: 'Courier New', Courier, monospace;">
                    {footfall_val}
                </div>
                <div style="font-size: 0.72rem; color: #8b949e; margin-top: 4px;">
                    {footfall_sub}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        bottleneck_val = kpis.get("peak_bottleneck_zone", "None") if has_data else "N/A"
        bottleneck_color = "#ff1744" if bottleneck_val not in ("None", "N/A") and has_data else "#8b949e"
        bottleneck_sub = (
            f"Avg Speed: {kpis.get('avg_speed_mps', 0.0):.2f} m/s"
            if has_data
            else "No bottleneck detected"
        )
        st.markdown(
            f"""
            <div style="background: #161b22; border: 1px solid #30363d; border-top: 3px solid {bottleneck_color}; border-radius: 14px; padding: 14px 18px; font-family: Arial, Helvetica, sans-serif;">
                <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; margin-bottom: 6px;">
                    Peak Bottleneck Zone
                </div>
                <div style="font-size: 1.45rem; font-weight: 700; color: {bottleneck_color}; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
                    {bottleneck_val}
                </div>
                <div style="font-size: 0.72rem; color: #8b949e; margin-top: 4px;">
                    {bottleneck_sub}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        is_calibrated = kpis.get("is_density_calibrated", False)
        density_val = kpis.get("density_display", "N/A") if has_data else "N/A"
        density_color = "#ffd600" if is_calibrated and has_data else "#8b949e"
        density_sub = "Metric Zone Density" if is_calibrated else "Uncalibrated"
        st.markdown(
            f"""
            <div style="background: #161b22; border: 1px solid #30363d; border-top: 3px solid {density_color}; border-radius: 14px; padding: 14px 18px; font-family: Arial, Helvetica, sans-serif;">
                <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; margin-bottom: 6px;">
                    Peak Crowd Density
                </div>
                <div style="font-size: 1.55rem; font-weight: 700; color: {density_color}; font-family: 'Courier New', Courier, monospace;">
                    {density_val}
                </div>
                <div style="font-size: 0.72rem; color: #8b949e; margin-top: 4px;">
                    {density_sub}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        max_delay = kpis.get("max_transit_delay_sec", 0.0) if has_data else 0.0
        avg_delay = kpis.get("avg_transit_delay_sec", 0.0) if has_data else 0.0
        delay_str = f"{max_delay:.1f} s" if has_data else "N/A"
        delay_color = "#ff9100" if max_delay > 15 else "#00e676"
        st.markdown(
            f"""
            <div style="background: #161b22; border: 1px solid #30363d; border-top: 3px solid {delay_color}; border-radius: 14px; padding: 14px 18px; font-family: Arial, Helvetica, sans-serif;">
                <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; margin-bottom: 6px;">
                    Max Transit Delay
                </div>
                <div style="font-size: 1.85rem; font-weight: 700; color: {delay_color}; font-family: 'Courier New', Courier, monospace;">
                    {delay_str}
                </div>
                <div style="font-size: 0.72rem; color: #8b949e; margin-top: 4px;">
                    Avg Delay: {avg_delay:.1f}s across active scope
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
