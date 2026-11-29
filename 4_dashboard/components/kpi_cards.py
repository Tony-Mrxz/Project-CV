"""
Campus Vision AI - Top KPI Cards Component
Renders the 4 core surveillance analytics metrics with dark-mode aesthetic,
status threshold coloring, and strict data provenance transparency.
"""

import streamlit as st
from typing import Dict, Any

def render_kpi_cards(kpis: Dict[str, Any]) -> None:
    """
    Renders the 4 prominent KPI cards horizontally:
    1. Current Total Footfall
    2. Peak Bottleneck Zone
    3. Highest Crowd Density (people/m²)
    4. Maximum Transit Delay (seconds)
    """
    col1, col2, col3, col4 = st.columns(4)

    has_data = kpis.get("has_data", False)

    # 1. Current Total Footfall
    with col1:
        footfall_val = f"{kpis.get('total_footfall', 0):,}" if has_data else "N/A"
        footfall_sub = "Active Scope Detections" if has_data else "No records in filter"
        st.markdown(
            f"""
            <div style="background: #161b22; border: 1px solid #30363d; border-top: 3px solid #00e5ff; border-radius: 8px; padding: 14px 18px; box-shadow: 0 4px 12px rgba(0,0,0,0.3);">
                <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; margin-bottom: 6px;">
                    👥 Current Total Footfall
                </div>
                <div style="font-size: 1.85rem; font-weight: 700; color: #00e5ff; font-family: monospace;">
                    {footfall_val}
                </div>
                <div style="font-size: 0.72rem; color: #8b949e; margin-top: 4px;">
                    {footfall_sub}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 2. Peak Bottleneck Zone
    with col2:
        bottleneck_val = kpis.get("peak_bottleneck_zone", "None") if has_data else "N/A"
        bottleneck_color = "#ff1744" if bottleneck_val != "None" and has_data else "#8b949e"
        bottleneck_sub = "High Flow Resistance" if has_data else "No bottleneck detected"
        st.markdown(
            f"""
            <div style="background: #161b22; border: 1px solid #30363d; border-top: 3px solid {bottleneck_color}; border-radius: 8px; padding: 14px 18px; box-shadow: 0 4px 12px rgba(0,0,0,0.3);">
                <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; margin-bottom: 6px;">
                    ⚠️ Peak Bottleneck Zone
                </div>
                <div style="font-size: 1.45rem; font-weight: 700; color: {bottleneck_color}; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
                    {bottleneck_val}
                </div>
                <div style="font-size: 0.72rem; color: #8b949e; margin-top: 4px;">
                    {bottleneck_sub}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 3. Highest Crowd Density (people/m²)
    with col3:
        is_calibrated = kpis.get("is_density_calibrated", False)
        density_val = kpis.get("density_display", "N/A") if has_data else "N/A"
        density_color = "#ffd600" if is_calibrated and has_data else "#8b949e"
        density_sub = "Calibrated Ground Area" if is_calibrated else "Uncalibrated Sensor"
        st.markdown(
            f"""
            <div style="background: #161b22; border: 1px solid #30363d; border-top: 3px solid {density_color}; border-radius: 8px; padding: 14px 18px; box-shadow: 0 4px 12px rgba(0,0,0,0.3);">
                <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; margin-bottom: 6px;">
                    📐 Highest Crowd Density
                </div>
                <div style="font-size: 1.65rem; font-weight: 700; color: {density_color}; font-family: monospace;">
                    {density_val}
                </div>
                <div style="font-size: 0.72rem; color: #8b949e; margin-top: 4px;">
                    {density_sub}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 4. Maximum Transit Delay (seconds)
    with col4:
        max_delay = kpis.get("max_transit_delay_sec", 0.0) if has_data else 0.0
        avg_delay = kpis.get("avg_transit_delay_sec", 0.0) if has_data else 0.0
        delay_str = f"{max_delay:.1f} s" if has_data else "N/A"
        delay_color = "#ff9100" if max_delay > 30 else "#00e676"
        st.markdown(
            f"""
            <div style="background: #161b22; border: 1px solid #30363d; border-top: 3px solid {delay_color}; border-radius: 8px; padding: 14px 18px; box-shadow: 0 4px 12px rgba(0,0,0,0.3);">
                <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; margin-bottom: 6px;">
                    ⏳ Max Transit Delay
                </div>
                <div style="font-size: 1.85rem; font-weight: 700; color: {delay_color}; font-family: monospace;">
                    {delay_str}
                </div>
                <div style="font-size: 0.72rem; color: #8b949e; margin-top: 4px;">
                    Avg Delay: {avg_delay:.1f}s across active zones
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
