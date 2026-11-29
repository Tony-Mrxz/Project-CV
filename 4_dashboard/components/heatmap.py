"""
4_dashboard/components/heatmap.py
---------------------------------
2D Metric Floorplan Congestion Heatmap (Schema A + `data/zones_*.json`).
Dynamically scales axes to observed metric `floor_x`/`floor_y` coordinates
and calibrated zone polygons.
"""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.analytics import compute_gaussian_kde_heatmap, load_zones_from_json

_ZONE_COLORS = ["#00e5ff", "#00e676", "#ff9100", "#d2a8ff", "#ff7b72"]


def _compute_axis_bounds(
    df: pd.DataFrame, zones: list[dict]
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Compute metric (x_range, y_range) covering both detections and zone polygons."""
    xs: list[float] = []
    ys: list[float] = []

    if df is not None and not df.empty and "floor_x" in df.columns and "floor_y" in df.columns:
        valid = df[["floor_x", "floor_y"]].dropna()
        xs.extend(valid["floor_x"].astype(float).tolist())
        ys.extend(valid["floor_y"].astype(float).tolist())

    for z in zones:
        for px, py in z.get("polygon", []):
            xs.append(float(px))
            ys.append(float(py))

    if not xs or not ys:
        return (0.0, 20.0), (0.0, 15.0)

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    pad_x = max(1.0, (xmax - xmin) * 0.12)
    pad_y = max(1.0, (ymax - ymin) * 0.12)

    x_lo = 0.0 if xmin >= 0 and xmin <= pad_x else xmin - pad_x
    y_lo = 0.0 if ymin >= 0 and ymin <= pad_y else ymin - pad_y
    return (x_lo, xmax + pad_x), (y_lo, ymax + pad_y)


def render_congestion_heatmap(
    df_filtered: pd.DataFrame,
    colormap: str = "inferno",
    zones_cfg: Optional[pd.DataFrame] = None,
    camera_id: str = "ALL",
) -> None:
    """Render dynamic metric 2D floorplan heatmap with calibrated zone overlays."""
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <div style="font-size: 1.1rem; font-weight: 600; color: #c9d1d9;">
                🗺️ 2D Metric Floorplan Congestion Heatmap
            </div>
            <div style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 2px 8px; font-size: 0.72rem; color: #ff9100; font-family: monospace;">
                METRIC GAUSSIAN KDE (m)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    json_zones = load_zones_from_json()
    if camera_id and camera_id != "ALL":
        cam_zones = [z for z in json_zones if not z.get("cam_id") or z["cam_id"] == camera_id]
        if cam_zones:
            json_zones = cam_zones

    x_range, y_range = _compute_axis_bounds(df_filtered, json_zones)
    kde_res = compute_gaussian_kde_heatmap(
        df_filtered, grid_res=100, x_range=x_range, y_range=y_range
    )

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=120)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#131720")

    ax.set_xlim(*x_range)
    ax.set_ylim(*y_range)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, which="both", color="#21262d", linestyle="--", linewidth=0.6, alpha=0.7)

    if kde_res["success"]:
        cmap_name = colormap if colormap in ("inferno", "jet", "viridis") else "inferno"
        cf = ax.contourf(
            kde_res["X"],
            kde_res["Y"],
            kde_res["Z"],
            levels=30,
            cmap=cmap_name,
            alpha=0.75,
            antialiased=True,
        )
        cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8, colors="#8b949e")
        cbar.set_label("Relative Spatial Concentration", color="#8b949e", fontsize=8, labelpad=8)
    else:
        cx = (x_range[0] + x_range[1]) * 0.5
        cy = (y_range[0] + y_range[1]) * 0.5
        ax.text(
            cx,
            cy,
            f"Insufficient Detection Data\n({kde_res['sample_count']} detections in window)",
            color="#8b949e",
            fontsize=10,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.8", facecolor="#161b22", edgecolor="#30363d"),
        )

    # Overlay calibrated zone polygons from data/zones_*.json
    for idx, z in enumerate(json_zones):
        pts = np.asarray(z["polygon"], dtype=float)
        color = _ZONE_COLORS[idx % len(_ZONE_COLORS)]
        poly = patches.Polygon(
            pts,
            closed=True,
            linewidth=1.8,
            edgecolor=color,
            facecolor="none",
            linestyle="--",
            alpha=0.85,
        )
        ax.add_patch(poly)
        cx_z, cy_z = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        ax.text(
            cx_z,
            cy_z,
            str(z["zone_id"]).upper(),
            color=color,
            fontsize=8,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="square,pad=0.2", facecolor="#0e1117", edgecolor=color, alpha=0.75),
        )

    # Scatter projected floor coordinates
    if df_filtered is not None and not df_filtered.empty and "floor_x" in df_filtered.columns and "floor_y" in df_filtered.columns:
        valid_pts = df_filtered[["floor_x", "floor_y"]].dropna()
        ax.scatter(
            valid_pts["floor_x"],
            valid_pts["floor_y"],
            s=16,
            color="#ffffff",
            alpha=0.45,
            edgecolors="none",
        )

    ax.set_xlabel("Floor X Coordinate (meters)", color="#8b949e", fontsize=8, labelpad=6)
    ax.set_ylabel("Floor Y Coordinate (meters)", color="#8b949e", fontsize=8, labelpad=6)
    ax.tick_params(colors="#8b949e", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown(
        f"""
        <div style="background: #161b22; border-left: 3px solid #58a6ff; padding: 8px 12px; border-radius: 4px; font-size: 0.74rem; color: #8b949e; margin-top: 4px;">
            <strong style="color: #c9d1d9;">Metric Calibration Active:</strong>
            Axes scaled dynamically to [{x_range[0]:.1f}m, {x_range[1]:.1f}m] × [{y_range[0]:.1f}m, {y_range[1]:.1f}m].
            Loaded {len(json_zones)} calibrated polygon(s) from <code>data/zones_*.json</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )
