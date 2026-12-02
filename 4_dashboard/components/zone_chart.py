"""
4_dashboard/components/zone_chart.py
------------------------------------
Dynamic Zone-wise Congestion Analysis component (Schema A).
"""

from __future__ import annotations

from typing import Optional

import altair as alt
import pandas as pd
import streamlit as st

from utils.analytics import DEFAULT_LENGTH_M, ZONE_DEFAULTS, estimate_delay_sec

_PALETTE = ["#00e5ff", "#00e676", "#ff9100", "#d2a8ff", "#ff7b72", "#58a6ff"]


def render_zone_congestion_analysis(
    df_filtered: Optional[pd.DataFrame] = None,
    df_zone_metrics: Optional[pd.DataFrame] = None,
) -> None:
    """Render live Schema-A zone congestion bar chart and breakdown cards."""
    st.markdown(
        '<div style="border-top: 1px solid #30363d; padding-top: 20px; margin-top: 25px; margin-bottom: 12px; font-family: Arial, Helvetica, sans-serif;">'
        '<div style="display: flex; justify-content: space-between; align-items: center;">'
        '<span style="font-size: 1.25rem; font-weight: 700; color: #c9d1d9;">Zone-wise Congestion Analysis</span>'
        '<span style="background: #1c2738; border: 1px solid #1f6feb; border-radius: 999px; padding: 2px 10px; font-size: 0.7rem; color: #58a6ff; font-family: \'Courier New\', Courier, monospace;">LIVE SQLITE TELEMETRY</span>'
        "</div>"
        '<div style="font-size: 0.82rem; color: #8b949e; margin-top: 4px;">'
        "Dynamic breakdown of detections, walking speed, and estimated transit delay by <code>zone_id</code>."
        "</div></div>",
        unsafe_allow_html=True,
    )

    if df_filtered is None or df_filtered.empty:
        st.info("No detection records match the active camera/time filter for zone breakdown.")
        return

    work = df_filtered.copy()
    work["zone_id"] = work["zone_id"].fillna("Unassigned")

    zm_delays = {}
    zm_density = {}
    if df_zone_metrics is not None and not df_zone_metrics.empty:
        zm = df_zone_metrics.copy()
        zm["zone_id"] = zm["zone_id"].fillna("Unassigned")
        zm_delays = zm.groupby("zone_id")["avg_delay_sec"].mean().to_dict()
        zm_density = zm.groupby("zone_id")["density_ppm2"].max().to_dict()

    rows = []
    total = len(work)
    for idx, (zid, grp) in enumerate(work.groupby("zone_id")):
        cnt = int(len(grp))
        valid_spd = grp["speed_mps"].dropna() if "speed_mps" in grp.columns else pd.Series(dtype=float)
        avg_spd = float(valid_spd.mean()) if not valid_spd.empty else 0.0
        length_m = ZONE_DEFAULTS.get(str(zid), {}).get("length_m", DEFAULT_LENGTH_M)
        if str(zid) in zm_delays and pd.notna(zm_delays[str(zid)]):
            avg_dly = float(zm_delays[str(zid)])
        elif not valid_spd.empty:
            avg_dly = float(valid_spd.apply(lambda s: estimate_delay_sec(s, length_m)).mean())
        else:
            avg_dly = 0.0

        rows.append(
            {
                "Zone": str(zid),
                "Detection Count": cnt,
                "SharePct": round(cnt / max(total, 1) * 100.0, 1),
                "Avg Speed (m/s)": round(avg_spd, 2),
                "Avg Delay (s)": round(avg_dly, 1),
                "Peak Density": round(float(zm_density.get(str(zid), 0.0)), 3),
                "Color": _PALETTE[idx % len(_PALETTE)],
            }
        )

    chart_df = pd.DataFrame(rows).sort_values("Detection Count", ascending=False).reset_index(drop=True)
    chart_df["Percentage"] = chart_df["SharePct"].map(lambda p: f"{p:.1f}%")

    col_chart, col_breakdown = st.columns([1.35, 1.0], gap="medium")

    with col_chart:
        with st.container(border=True):
            max_cnt = max(int(chart_df["Detection Count"].max()), 1)
            bars = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=50)
                .encode(
                    x=alt.X(
                        "Zone:N",
                        sort=None,
                        axis=alt.Axis(labelAngle=0, labelColor="#c9d1d9", title=None),
                    ),
                    y=alt.Y(
                        "Detection Count:Q",
                        axis=alt.Axis(labelColor="#8b949e", title="Detection Count", gridColor="#21262d"),
                        scale=alt.Scale(domain=[0, max_cnt * 1.25]),
                    ),
                    color=alt.Color("Color:N", scale=None, legend=None),
                    tooltip=[
                        alt.Tooltip("Zone:N"),
                        alt.Tooltip("Detection Count:Q"),
                        alt.Tooltip("Percentage:N", title="Traffic Share"),
                        alt.Tooltip("Avg Speed (m/s):Q"),
                        alt.Tooltip("Avg Delay (s):Q"),
                    ],
                )
            )
            labels = (
                alt.Chart(chart_df)
                .mark_text(align="center", baseline="bottom", dy=-6, color="#ffffff", fontWeight="bold")
                .encode(x=alt.X("Zone:N", sort=None), y="Detection Count:Q", text="Detection Count:Q")
            )
            st.altair_chart(
                (bars + labels)
                .properties(height=260, background="#131720")
                .configure(background="#131720", font="Arial, Helvetica, sans-serif")
                .configure_axis(
                    domainColor="#30363d",
                    tickColor="#30363d",
                    gridColor="#21262d",
                    labelColor="#c9d1d9",
                    titleColor="#8b949e",
                )
                .configure_view(strokeWidth=0, fill="#131720"),
                theme=None,
                use_container_width=True,
            )

    with col_breakdown:
        with st.container(border=True):
            st.markdown(
                '<div style="font-size: 0.85rem; font-weight: 700; color: #00e5ff; margin-bottom: 12px; text-transform: uppercase; font-family: Arial, Helvetica, sans-serif;">Zone Traffic Breakdown</div>',
                unsafe_allow_html=True,
            )
            for _, r in chart_df.iterrows():
                dly = r["Avg Delay (s)"]
                if dly >= 20.0:
                    badge_txt, badge_fg, badge_bg = "HIGH CONGESTION", "#ff1744", "#2d1419"
                elif dly >= 8.0:
                    badge_txt, badge_fg, badge_bg = "MODERATE FLOW", "#ff9100", "#2e2305"
                else:
                    badge_txt, badge_fg, badge_bg = "FREE FLOW", "#00e676", "#122822"

                st.markdown(
                    f'<div style="background: #131720; border-left: 3px solid {r["Color"]}; border-radius: 12px; padding: 10px 14px; margin-bottom: 8px; font-family: Arial, Helvetica, sans-serif;">'
                    f'<div style="display: flex; justify-content: space-between; align-items: center;">'
                    f'<span style="font-weight: 600; color: #ffffff; font-size: 0.85rem;">{r["Zone"]}</span>'
                    f'<span style="color: {badge_fg}; font-size: 0.7rem; font-weight: 700; font-family: \'Courier New\', Courier, monospace; background: {badge_bg}; padding: 2px 8px; border-radius: 999px;">{badge_txt}</span>'
                    f"</div>"
                    f'<div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #8b949e; margin-top: 4px;">'
                    f'<span>Detections: <strong style="color: {r["Color"]};">{r["Detection Count"]}</strong> ({r["Percentage"]})</span>'
                    f'<span>Speed: <strong>{r["Avg Speed (m/s)"]:.2f} m/s</strong> | Delay: <strong style="color: #ff9100;">{dly:.1f}s</strong></span>'
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
