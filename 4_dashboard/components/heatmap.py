"""
Campus Vision AI - 2D Floorplan Congestion Heatmap Component
Renders the top-down architectural floorplan overlaid with a 2D Gaussian KDE
spatial congestion surface, zone boundaries, and calibrated spatial annotations.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional, Dict, Any
from utils.analytics import compute_gaussian_kde_heatmap, get_zone_configurations

def render_congestion_heatmap(
    df_filtered: pd.DataFrame,
    colormap: str = "inferno",
    zones_cfg: Optional[pd.DataFrame] = None
) -> None:
    """
    Renders the 2D Congestion Heatmap in the right split-screen column.
    """
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <div style="font-size: 1.1rem; font-weight: 600; color: #c9d1d9;">
                🗺️ 2D Campus Floorplan Congestion Heatmap
            </div>
            <div style="background: #21262d; border: 1px solid #30363d; border-radius: 4px; padding: 2px 8px; font-size: 0.72rem; color: #ff9100; font-family: monospace;">
                TOP-DOWN GAUSSIAN KDE
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if zones_cfg is None:
        zones_cfg = get_zone_configurations()

    # Compute Gaussian KDE
    kde_res = compute_gaussian_kde_heatmap(df_filtered, grid_res=100)

    # Setup Matplotlib figure with dark-mode surveillance theme
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=120)
    fig.patch.set_facecolor('#0e1117')
    ax.set_facecolor('#131720')

    # Coordinate space is 0 to 100 meters / normalized coordinates
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    # Draw architectural floor grid
    ax.grid(True, which='both', color='#21262d', linestyle='--', linewidth=0.6, alpha=0.7)

    # 1. Plot KDE Density Surface if available
    if kde_res["success"]:
        X = kde_res["X"]
        Y = kde_res["Y"]
        Z = kde_res["Z"]
        # Contour fill with colormap
        cmap_name = colormap if colormap in ["inferno", "jet"] else "inferno"
        cf = ax.contourf(X, Y, Z, levels=30, cmap=cmap_name, alpha=0.75, antialiased=True)
        # Add colorbar
        cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8, colors='#8b949e')
        cbar.set_label('Relative Spatial Concentration', color='#8b949e', fontsize=8, labelpad=8)
    else:
        # Subtle pattern if insufficient data
        ax.text(
            50, 50, f"Insufficient Detection Data\n({kde_res['sample_count']} detections in window)",
            color='#8b949e', fontsize=10, ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='#161b22', edgecolor='#30363d')
        )

    # 2. Draw and Label the Three Key Campus Zones
    zone_boxes = [
        {"id": "Intersection_A", "name": "Intersection A", "xy": (30, 30), "w": 35, "h": 35, "color": "#00e5ff", "border": "#00e5ff"},
        {"id": "Corridor_North", "name": "Corridor North", "xy": (35, 65), "w": 30, "h": 30, "color": "#00e676", "border": "#00e676"},
        {"id": "Dining_Hall", "name": "Dining Hall", "xy": (65, 10), "w": 30, "h": 35, "color": "#ff9100", "border": "#ff9100"},
    ]

    for zb in zone_boxes:
        rect = patches.Rectangle(
            zb["xy"], zb["w"], zb["h"],
            linewidth=1.8, edgecolor=zb["border"], facecolor='none',
            linestyle='--', alpha=0.85
        )
        ax.add_patch(rect)
        # Zone text tag
        ax.text(
            zb["xy"][0] + zb["w"]/2, zb["xy"][1] + zb["h"] - 4,
            zb["name"].upper(),
            color=zb["color"], fontsize=8.5, fontweight='bold',
            ha='center', va='top',
            bbox=dict(boxstyle='square,pad=0.2', facecolor='#0e1117', edgecolor=zb["border"], alpha=0.8)
        )

    # 3. Scatter raw detection points with low opacity to show individual ground tracks
    if not df_filtered.empty and "floor_x" in df_filtered.columns and "floor_y" in df_filtered.columns:
        ax.scatter(
            df_filtered["floor_x"], df_filtered["floor_y"],
            s=12, color='#ffffff', alpha=0.35, edgecolors='none', label='Detections'
        )

    # Axis styling
    ax.set_xlabel("Floorplan X Coordinate (meters)", color='#8b949e', fontsize=8, labelpad=6)
    ax.set_ylabel("Floorplan Y Coordinate (meters)", color='#8b949e', fontsize=8, labelpad=6)
    ax.tick_params(colors='#8b949e', labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#30363d')

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    # Clarification Alert Note
    st.markdown(
        """
        <div style="background: #161b22; border-left: 3px solid #58a6ff; padding: 8px 12px; border-radius: 4px; font-size: 0.74rem; color: #8b949e; margin-top: 4px;">
            <strong style="color: #c9d1d9;">Spatial Calibration Note:</strong>
            The 2D Gaussian KDE visualization illustrates relative spatial probability density and footfall clustering across campus zones.
            It does not automatically equal calibrated people/m²; exact volumetric density is calculated separately using verified geometric zone boundaries.
        </div>
        """,
        unsafe_allow_html=True
    )
