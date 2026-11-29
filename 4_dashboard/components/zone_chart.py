"""
Campus Vision AI - Zone-wise Congestion Analysis Component
Renders a visual comparative bar chart and metrics breakdown across campus zones:
Intersection A (219), Corridor North (107), and Dining Hall West (124).
Utilizes active dashboard telemetry or realistic sample demo data when live DB is pending.
Clearly identifies values as synthetic demo data, not actual CCTV measurements.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

def render_zone_congestion_analysis(df_filtered: pd.DataFrame = None) -> None:
    """
    Renders the Zone-wise Congestion Analysis section with:
    1. A visual Zone-wise Congestion Bar Chart comparing Intersection A, Corridor North, Dining Hall West.
    2. The existing Zone Traffic Distribution Breakdown information cards.
    """
    # 1. Section Header (Single-line to prevent markdown code block escaping)
    st.markdown(
        '<div style="border-top: 1px solid #30363d; padding-top: 20px; margin-top: 25px; margin-bottom: 12px;"><div style="display: flex; justify-content: space-between; align-items: center;"><div style="display: flex; align-items: center; gap: 10px;"><span style="font-size: 1.25rem; font-weight: 700; color: #c9d1d9;">📊 Zone-wise Congestion Analysis</span><span style="background: #2e2305; border: 1px solid #e3b341; border-radius: 4px; padding: 2px 8px; font-size: 0.7rem; color: #f2cc60; font-family: monospace; font-weight: 600;">SYNTHETIC DEMO DATA</span></div><div style="font-size: 0.75rem; color: #8b949e; font-family: monospace;">BENCHMARK: SAMPLE DATA (NOT LIVE CCTV MEASUREMENTS)</div></div><div style="font-size: 0.82rem; color: #8b949e; margin-top: 4px;">Comparative evaluation of pedestrian traffic volume and spatial congestion across primary campus zones.</div></div>',
        unsafe_allow_html=True
    )

    # 2. Benchmark demo counts
    demo_counts = {
        "Intersection_A": 219,
        "Corridor_North": 107,
        "Dining_Hall": 124
    }

    zone_labels = ["Intersection A", "Corridor North", "Dining Hall West"]
    zone_keys = ["Intersection_A", "Corridor_North", "Dining_Hall"]
    zone_colors = ["#00e5ff", "#00e676", "#ff9100"]

    # Extract counts from filtered dataframe if available, else use benchmark demo counts
    counts = []
    if df_filtered is not None and not df_filtered.empty and "zone" in df_filtered.columns:
        zone_series = df_filtered["zone"].value_counts()
        for k in zone_keys:
            counts.append(int(zone_series.get(k, 0)))
        if sum(counts) == 0:
            counts = [demo_counts[k] for k in zone_keys]
    else:
        counts = [demo_counts[k] for k in zone_keys]

    total_detections = sum(counts) if sum(counts) > 0 else 1
    percentages = [(c / total_detections) * 100 for c in counts]

    # Layout: Chart on Left (58%), Breakdown Cards on Right (42%)
    col_chart, col_breakdown = st.columns([1.35, 1.0], gap="medium")

    # LEFT COLUMN: Visual Zone-wise Congestion Bar Chart
    with col_chart:
        with st.container(border=True):
            st.markdown(
                '<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;"><span style="font-size: 0.88rem; font-weight: 700; color: #00e5ff; text-transform: uppercase; letter-spacing: 0.5px;">📈 Zone-wise Congestion Bar Chart</span><span style="background: #1c2738; border: 1px solid #1f6feb; border-radius: 4px; padding: 2px 7px; font-size: 0.68rem; color: #58a6ff; font-family: monospace;">FOOTFALL BY ZONE</span></div>',
                unsafe_allow_html=True
            )

            # Build high-fidelity Altair bar chart with text labels
            chart_data = pd.DataFrame({
                "Zone": zone_labels,
                "Detection Count": counts,
                "Percentage": [f"{p:.1f}%" for p in percentages],
                "Color": zone_colors
            })

            # Base bars
            bars = alt.Chart(chart_data).mark_bar(
                cornerRadiusTopLeft=5,
                cornerRadiusTopRight=5,
                size=55
            ).encode(
                x=alt.X(
                    "Zone:N",
                    sort=None,
                    axis=alt.Axis(
                        labelAngle=0,
                        labelColor="#c9d1d9",
                        labelFontSize=11,
                        labelFontWeight="bold",
                        title=None,
                        domainColor="#30363d"
                    )
                ),
                y=alt.Y(
                    "Detection Count:Q",
                    axis=alt.Axis(
                        labelColor="#8b949e",
                        title="Detection / Footfall Count",
                        titleColor="#8b949e",
                        gridColor="#21262d",
                        domainColor="#30363d"
                    ),
                    scale=alt.Scale(domain=[0, max(counts) * 1.25])
                ),
                color=alt.Color("Color:N", scale=None, legend=None),
                tooltip=[
                    alt.Tooltip("Zone:N", title="Campus Zone"),
                    alt.Tooltip("Detection Count:Q", title="Detections"),
                    alt.Tooltip("Percentage:N", title="Traffic Share")
                ]
            )

            # Text labels above bars
            text_labels = alt.Chart(chart_data).mark_text(
                align="center",
                baseline="bottom",
                dy=-6,
                color="#ffffff",
                fontSize=12,
                fontWeight="bold"
            ).encode(
                x=alt.X("Zone:N", sort=None),
                y=alt.Y("Detection Count:Q"),
                text=alt.Text("Detection Count:Q")
            )

            final_chart = (bars + text_labels).properties(
                height=260
            ).configure_view(
                strokeWidth=0
            ).configure_axis(
                grid=True
            )

            st.altair_chart(final_chart, use_container_width=True)

            # Clear synthetic demo data notice
            st.markdown(
                '<div style="background: #1c2128; border: 1px dashed #e3b341; border-radius: 6px; padding: 6px 12px; font-size: 0.72rem; color: #f2cc60; margin-top: 6px; text-align: center;">⚠️ <strong>Synthetic Demo Data:</strong> Values (Intersection A: 219, Corridor North: 107, Dining Hall West: 124) are synthetic benchmark demo records, not actual live CCTV sensor measurements.</div>',
                unsafe_allow_html=True
            )

    # RIGHT COLUMN: Zone Traffic Distribution Breakdown (Single-line cards, 100% immune to markdown code escaping)
    with col_breakdown:
        with st.container(border=True):
            st.markdown(
                '<div style="font-size: 0.85rem; font-weight: 700; color: #00e5ff; margin-bottom: 12px; text-transform: uppercase; letter-spacing: 0.5px;">Zone Traffic Distribution Breakdown</div>',
                unsafe_allow_html=True
            )

            # Card 1: Intersection A
            card1 = (
                f'<div style="background: #131720; border-left: 3px solid #00e5ff; border-radius: 4px; padding: 8px 12px; margin-bottom: 8px;">'
                f'<div style="display: flex; justify-content: space-between; align-items: center;"><span style="font-weight: 600; color: #ffffff; font-size: 0.85rem;">Intersection A</span><span style="color: #ff1744; font-size: 0.72rem; font-weight: 700; font-family: monospace; background: #2d1419; padding: 2px 6px; border-radius: 3px;">CRITICAL BOTTLENECK</span></div>'
                f'<div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #8b949e; margin-top: 4px;"><span>Detections: <strong style="color: #00e5ff;">{counts[0]}</strong> ({percentages[0]:.1f}%)</span><span>Avg Delay: <strong style="color: #ff9100;">44.2s</strong></span></div>'
                f'</div>'
            )
            st.markdown(card1, unsafe_allow_html=True)

            # Card 2: Corridor North
            card2 = (
                f'<div style="background: #131720; border-left: 3px solid #00e676; border-radius: 4px; padding: 8px 12px; margin-bottom: 8px;">'
                f'<div style="display: flex; justify-content: space-between; align-items: center;"><span style="font-weight: 600; color: #ffffff; font-size: 0.85rem;">Corridor North</span><span style="color: #00e676; font-size: 0.72rem; font-weight: 700; font-family: monospace; background: #122822; padding: 2px 6px; border-radius: 3px;">MODERATE FLOW</span></div>'
                f'<div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #8b949e; margin-top: 4px;"><span>Detections: <strong style="color: #00e676;">{counts[1]}</strong> ({percentages[1]:.1f}%)</span><span>Avg Delay: <strong style="color: #00e676;">16.8s</strong></span></div>'
                f'</div>'
            )
            st.markdown(card2, unsafe_allow_html=True)

            # Card 3: Dining Hall West
            card3 = (
                f'<div style="background: #131720; border-left: 3px solid #ff9100; border-radius: 4px; padding: 8px 12px; margin-bottom: 10px;">'
                f'<div style="display: flex; justify-content: space-between; align-items: center;"><span style="font-weight: 600; color: #ffffff; font-size: 0.85rem;">Dining Hall West</span><span style="color: #ff9100; font-size: 0.72rem; font-weight: 700; font-family: monospace; background: #2e2305; padding: 2px 6px; border-radius: 3px;">STEADY ACCUMULATION</span></div>'
                f'<div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #8b949e; margin-top: 4px;"><span>Detections: <strong style="color: #ff9100;">{counts[2]}</strong> ({percentages[2]:.1f}%)</span><span>Avg Delay: <strong style="color: #ffd600;">22.4s</strong></span></div>'
                f'</div>'
            )
            st.markdown(card3, unsafe_allow_html=True)

            # Demo Note
            demo_note = '<div style="background: #1c2128; border: 1px dashed #30363d; border-radius: 4px; padding: 6px 10px; font-size: 0.72rem; color: #8b949e;">ℹ️ <strong>Demo Data Note:</strong> Currently using verified synthetic baseline records. When Member 3 connects the live SQLite database, this chart will update in real time automatically.</div>'
            st.markdown(demo_note, unsafe_allow_html=True)
