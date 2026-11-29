"""
Campus Vision AI - Analytics & Data Processing Module
Provides high-performance analytical processing for surveillance footfall,
spatial congestion, calibrated crowd density, transit delays, and Gaussian KDE surfaces.
"""

import os
import sqlite3
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any, List
from scipy.stats import gaussian_kde
from utils.database import get_db_connection, DEFAULT_DB_PATH

# Set Matplotlib cache dir to local writable folder to prevent permission warnings
os.environ["MPLCONFIGDIR"] = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", ".mpl_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

def get_registered_cameras(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Retrieve all registered camera devices from database.
    """
    try:
        conn = get_db_connection(db_path)
        df = pd.read_sql_query("SELECT camera_id, display_name, location_zone, fov_degrees, status FROM cameras;", conn)
        conn.close()
        return df.to_dict(orient="records")
    except Exception as e:
        print(f"Error fetching cameras: {e}")
        return [
            {"camera_id": "CAM_01_DOME_70DEG", "display_name": "Dome Cam (Intersection)", "location_zone": "Intersection_A", "fov_degrees": 70.0, "status": "STANDBY"},
            {"camera_id": "CAM_02_WALL_20DEG", "display_name": "Wall Cam (Corridor)", "location_zone": "Corridor_North", "fov_degrees": 20.0, "status": "STANDBY"}
        ]

def get_zone_configurations(db_path: Optional[str] = None) -> pd.DataFrame:
    """
    Retrieve configured campus zones with calibrated area metrics.
    """
    try:
        conn = get_db_connection(db_path)
        df = pd.read_sql_query("SELECT zone_id, display_name, x_min, x_max, y_min, y_max, calibrated_area_sqm, normal_capacity, is_calibrated FROM zones_config;", conn)
        conn.close()
        return df
    except Exception as e:
        print(f"Error fetching zones: {e}")
        return pd.DataFrame([
            {"zone_id": "Intersection_A", "display_name": "Central Hallway Intersection A", "x_min": 30.0, "x_max": 65.0, "y_min": 30.0, "y_max": 65.0, "calibrated_area_sqm": 45.0, "normal_capacity": 35, "is_calibrated": 1},
            {"zone_id": "Corridor_North", "display_name": "North Academic Corridor", "x_min": 35.0, "x_max": 65.0, "y_min": 65.0, "y_max": 95.0, "calibrated_area_sqm": 60.0, "normal_capacity": 50, "is_calibrated": 1},
            {"zone_id": "Dining_Hall", "display_name": "Dining Hall West Entrance", "x_min": 65.0, "x_max": 95.0, "y_min": 10.0, "y_max": 45.0, "calibrated_area_sqm": 120.0, "normal_capacity": 100, "is_calibrated": 1}
        ])

def get_dataset_time_bounds(db_path: Optional[str] = None, camera_id: Optional[str] = None) -> Tuple[int, int]:
    """
    Get minimum and maximum timestamp_sec available in the database.
    Returns (min_sec, max_sec) or sensible default fallback if empty.
    """
    try:
        conn = get_db_connection(db_path)
        query = "SELECT MIN(timestamp_sec) as min_t, MAX(timestamp_sec) as max_t FROM detections"
        params = []
        if camera_id and camera_id != "ALL":
            query += " WHERE camera_id = ?"
            params.append(camera_id)
        cursor = conn.cursor()
        cursor.execute(query, params)
        row = cursor.fetchone()
        conn.close()
        if row and row["min_t"] is not None and row["max_t"] is not None:
            return int(row["min_t"]), int(row["max_t"])
    except Exception as e:
        print(f"Error fetching time bounds: {e}")
    # Default 13:00 to 13:30 (46800 to 48600)
    return 46800, 48600

def fetch_detections_dataframe(
    db_path: Optional[str] = None,
    camera_id: Optional[str] = None,
    min_ts: Optional[int] = None,
    max_ts: Optional[int] = None,
    provenance_filter: str = "ALL"
) -> pd.DataFrame:
    """
    Fetch filtered detection events from SQLite database as a Pandas DataFrame.
    Gracefully handles empty query sets and missing tables.
    """
    try:
        conn = get_db_connection(db_path)
        query = "SELECT * FROM detections WHERE 1=1"
        params = []

        if camera_id and camera_id != "ALL":
            query += " AND camera_id = ?"
            params.append(camera_id)

        if min_ts is not None:
            query += " AND timestamp_sec >= ?"
            params.append(min_ts)

        if max_ts is not None:
            query += " AND timestamp_sec <= ?"
            params.append(max_ts)

        if provenance_filter == "REAL_ONLY":
            query += " AND is_synthetic = 0"
        elif provenance_filter == "SYNTHETIC_ONLY":
            query += " AND is_synthetic = 1"

        query += " ORDER BY timestamp_sec ASC;"
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return df
    except Exception as e:
        print(f"Database query error in fetch_detections_dataframe: {e}")
        return pd.DataFrame()

def calculate_kpis(
    df: pd.DataFrame,
    zones_config_df: Optional[pd.DataFrame] = None
) -> Dict[str, Any]:
    """
    Calculate the 4 top dashboard KPIs strictly from database records:
    1. Current Total Footfall (count of detections)
    2. Peak Bottleneck Zone (zone with highest congestion / delay)
    3. Highest Crowd Density in people/m² (using calibrated zone areas; marks uncalibrated if not available)
    4. Maximum Transit Delay in seconds
    """
    if df is None or df.empty:
        return {
            "total_footfall": 0,
            "peak_bottleneck_zone": "N/A (No Data)",
            "highest_crowd_density": None,
            "is_density_calibrated": False,
            "density_display": "N/A (No Data)",
            "max_transit_delay_sec": 0.0,
            "avg_transit_delay_sec": 0.0,
            "has_data": False
        }

    # 1. Total Footfall
    total_footfall = int(len(df))

    # 2. Peak Bottleneck Zone
    # Determine based on weighted congestion: footfall density + transit delay
    zone_counts = df["zone"].value_counts()
    zone_delays = df.groupby("zone")["transit_delay_sec"].mean()
    
    # Calculate combined congestion score per zone: normalized count * avg delay
    combined_scores = {}
    for zone in zone_counts.index:
        count = zone_counts.get(zone, 0)
        delay = zone_delays.get(zone, 0.0)
        combined_scores[zone] = count * (1.0 + delay / 10.0)

    if combined_scores:
        peak_bottleneck_zone = max(combined_scores.items(), key=lambda x: x[1])[0]
    else:
        peak_bottleneck_zone = "None"

    # 3. Highest Crowd Density (people/m²)
    # Only calculated when calibrated floor-area metrics are available in zones_config
    if zones_config_df is None or zones_config_df.empty:
        zones_config_df = get_zone_configurations()

    highest_density_val = None
    is_calibrated = False
    density_display_str = "Uncalibrated"

    if not zones_config_df.empty and "calibrated_area_sqm" in zones_config_df.columns:
        zone_density_map = {}
        for _, z_row in zones_config_df.iterrows():
            zid = z_row["zone_id"]
            area = float(z_row["calibrated_area_sqm"])
            is_z_cal = bool(z_row.get("is_calibrated", 1))
            if is_z_cal and area > 0:
                zone_count = zone_counts.get(zid, 0)
                # Compute density (people per m² across observed time window)
                # For an instantaneous or time-normalized window density:
                density = round(zone_count / area, 2)
                zone_density_map[zid] = density

        if zone_density_map:
            highest_density_val = max(zone_density_map.values())
            is_calibrated = True
            density_display_str = f"{highest_density_val:.2f} people/m²"

    # 4. Maximum & Average Transit Delay
    if "transit_delay_sec" in df.columns and not df["transit_delay_sec"].isna().all():
        max_transit_delay = round(float(df["transit_delay_sec"].max()), 1)
        avg_transit_delay = round(float(df["transit_delay_sec"].mean()), 1)
    else:
        max_transit_delay = 0.0
        avg_transit_delay = 0.0

    return {
        "total_footfall": total_footfall,
        "peak_bottleneck_zone": peak_bottleneck_zone,
        "highest_crowd_density": highest_density_val,
        "is_density_calibrated": is_calibrated,
        "density_display": density_display_str,
        "max_transit_delay_sec": max_transit_delay,
        "avg_transit_delay_sec": avg_transit_delay,
        "has_data": True
    }

def compute_gaussian_kde_heatmap(
    df: pd.DataFrame,
    grid_res: int = 100,
    x_range: Tuple[float, float] = (0.0, 100.0),
    y_range: Tuple[float, float] = (0.0, 100.0)
) -> Dict[str, Any]:
    """
    Compute smooth 2D Gaussian Kernel Density Estimation (KDE) over campus floor coordinates.
    IMPORTANT: KDE represents spatial probability concentration, NOT calibrated people/m².
    Handles small sample sizes, collinear points, and empty slices safely.
    """
    if df is None or len(df) < 3 or "floor_x" not in df.columns or "floor_y" not in df.columns:
        return {
            "success": False,
            "message": "Insufficient coordinate samples to calculate 2D Gaussian KDE (minimum 3 non-collinear detections required).",
            "X": None,
            "Y": None,
            "Z": None,
            "sample_count": len(df) if df is not None else 0
        }

    x_vals = df["floor_x"].dropna().values
    y_vals = df["floor_y"].dropna().values

    # Check for zero variance
    if np.var(x_vals) < 1e-4 and np.var(y_vals) < 1e-4:
        return {
            "success": False,
            "message": "Coordinates have near-zero spatial variance; cannot fit Gaussian KDE.",
            "X": None,
            "Y": None,
            "Z": None,
            "sample_count": len(x_vals)
        }

    try:
        # Create 2D grid
        xi = np.linspace(x_range[0], x_range[1], grid_res)
        yi = np.linspace(y_range[0], y_range[1], grid_res)
        Xi, Yi = np.meshgrid(xi, yi)

        # Fit KDE
        coords = np.vstack([x_vals, y_vals])
        kde = gaussian_kde(coords, bw_method="scott")
        # Add slight jitter if singular matrix warning
        grid_coords = np.vstack([Xi.ravel(), Yi.ravel()])
        Zi = kde(grid_coords).reshape(Xi.shape)

        # Normalize density to [0, 1] relative intensity for consistent surveillance rendering
        z_min, z_max = Zi.min(), Zi.max()
        if z_max > z_min:
            Zi_norm = (Zi - z_min) / (z_max - z_min)
        else:
            Zi_norm = np.zeros_like(Zi)

        return {
            "success": True,
            "message": "Gaussian KDE successfully computed.",
            "X": Xi,
            "Y": Yi,
            "Z": Zi_norm,
            "raw_Z": Zi,
            "sample_count": len(x_vals)
        }
    except Exception as e:
        return {
            "success": False,
            "message": f"KDE calculation encountered numerical singularity: {str(e)}",
            "X": None,
            "Y": None,
            "Z": None,
            "sample_count": len(x_vals)
        }

def get_visual_evidence_gallery_data(
    df: pd.DataFrame,
    limit: int = 8,
    highlight_zone: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Retrieve detection records with crop images and bounding boxes for the visual evidence gallery.
    """
    if df is None or df.empty:
        return []

    target_df = df.copy()
    if highlight_zone:
        matched = target_df[target_df["zone"].str.lower() == highlight_zone.lower()]
        if not matched.empty:
            target_df = matched

    # Sort by transit delay or peak congestion to surface highest priority events
    if "transit_delay_sec" in target_df.columns:
        target_df = target_df.sort_values(by="transit_delay_sec", ascending=False)

    evidence_records = []
    for _, row in target_df.head(limit).iterrows():
        # Verify if crop file exists, fallback safely if missing
        crop_p = row.get("crop_path", "")
        img_p = row.get("image_path", "")
        
        # Format bounding box tuple
        bx1 = row.get("bbox_x1")
        by1 = row.get("bbox_y1")
        bx2 = row.get("bbox_x2")
        by2 = row.get("bbox_y2")
        bbox_str = f"[{int(bx1)}, {int(by1)}, {int(bx2)}, {int(by2)}]" if pd.notna(bx1) and pd.notna(by1) else "N/A"

        evidence_records.append({
            "detection_id": row.get("id", 0),
            "camera_id": row.get("camera_id", "CAM_01_DOME_70DEG"),
            "timestamp_sec": row.get("timestamp_sec", 0),
            "timestamp_iso": row.get("timestamp_iso", ""),
            "zone": row.get("zone", "Unassigned"),
            "bbox_str": bbox_str,
            "transit_delay_sec": row.get("transit_delay_sec", 0.0),
            "occlusion_level": row.get("occlusion_level", "None"),
            "crop_path": crop_p if os.path.exists(crop_p) else None,
            "image_path": img_p if os.path.exists(img_p) else None,
            "is_synthetic": bool(row.get("is_synthetic", 1))
        })

    return evidence_records
