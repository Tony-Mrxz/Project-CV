"""
utils/analytics.py
------------------
Schema-A analytics, KPI calculation, 2D Gaussian KDE heatmapping,
zone polygon loading, and visual evidence extraction.
"""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from utils.database import get_db_connection

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_ROOT_DIR, "data")

# Local writable Matplotlib cache
os.environ["MPLCONFIGDIR"] = os.path.join(_DATA_DIR, ".mpl_cache")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

# Default zone physical parameters (mirrors shared_db.py & query_engine.py)
ZONE_DEFAULTS: Dict[str, Dict[str, float]] = {
    "Intersection_A": {"area_m2": 120.0, "length_m": 15.0},
    "Corridor_North": {"area_m2": 60.0, "length_m": 25.0},
    "Dining_Hall":    {"area_m2": 200.0, "length_m": 20.0},
    "cam_01_zone_A":  {"area_m2": 40.0, "length_m": 8.0},
    "cam_01_zone_B":  {"area_m2": 40.0, "length_m": 8.0},
}
DEFAULT_AREA_M2 = 100.0
DEFAULT_LENGTH_M = 15.0


def _polygon_area(pts: List[List[float]]) -> float:
    """Compute polygon area in m^2 via shoelace formula."""
    if len(pts) < 3:
        return DEFAULT_AREA_M2
    arr = np.asarray(pts, dtype=np.float64)
    x, y = arr[:, 0], arr[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return round(area, 2) if area > 0 else DEFAULT_AREA_M2


def load_zones_from_json(data_dir: str = _DATA_DIR) -> List[Dict[str, Any]]:
    """Load calibrated metric zone polygons from `data/zones_*.json`."""
    zones: List[Dict[str, Any]] = []
    if not os.path.isdir(data_dir):
        return zones

    for path in sorted(glob.glob(os.path.join(data_dir, "zones_*.json"))):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception:
            continue

        cam_id = payload.get("cam_id", "") if isinstance(payload, dict) else ""
        raw_zones = payload.get("zones", payload) if isinstance(payload, dict) else payload
        if not isinstance(raw_zones, list):
            continue

        for idx, entry in enumerate(raw_zones):
            if not isinstance(entry, dict):
                continue
            zid = str(entry.get("zone_id", entry.get("id", entry.get("name", f"zone_{idx}"))))
            pts = entry.get("polygon", entry.get("polygon_meters", entry.get("points")))
            if not pts or len(pts) < 3:
                continue
            zones.append(
                {
                    "zone_id": zid,
                    "cam_id": entry.get("cam_id", cam_id),
                    "label": entry.get("label", zid),
                    "polygon": pts,
                    "area_m2": _polygon_area(pts),
                }
            )
    return zones


def get_registered_cameras(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieve distinct cameras ordered by most recently ingested first."""
    try:
        conn = get_db_connection(db_path)
        df = pd.read_sql_query(
            """
            SELECT
                camera_id,
                GROUP_CONCAT(DISTINCT zone_id) AS zones,
                COUNT(*) AS det_count,
                MAX(id) AS latest_id
            FROM detections
            WHERE camera_id IS NOT NULL
            GROUP BY camera_id
            ORDER BY latest_id DESC, camera_id ASC;
            """,
            conn,
        )
        conn.close()
        records = []
        for _, row in df.iterrows():
            records.append(
                {
                    "camera_id": row["camera_id"],
                    "location_zone": row["zones"] or "Unassigned",
                    "det_count": int(row["det_count"]),
                    "latest_id": int(row["latest_id"] or 0),
                }
            )
        return records
    except Exception as exc:
        print(f"Error fetching cameras: {exc}")
        return []


def get_zone_configurations(db_path: Optional[str] = None) -> pd.DataFrame:
    """
    Build zone configuration table from `zone_metrics`, `ZONE_DEFAULTS`,
    and `data/zones_*.json` polygons.
    """
    zone_map: Dict[str, Dict[str, Any]] = {}

    for zid, cfg in ZONE_DEFAULTS.items():
        zone_map[zid] = {
            "zone_id": zid,
            "area_m2": cfg["area_m2"],
            "length_m": cfg["length_m"],
            "polygon": None,
            "is_calibrated": True,
        }

    for z in load_zones_from_json():
        zid = z["zone_id"]
        existing = zone_map.get(zid, {})
        zone_map[zid] = {
            "zone_id": zid,
            "area_m2": existing.get("area_m2", z["area_m2"]),
            "length_m": existing.get("length_m", DEFAULT_LENGTH_M),
            "polygon": z["polygon"],
            "is_calibrated": True,
        }

    try:
        conn = get_db_connection(db_path)
        zm_df = pd.read_sql_query(
            "SELECT zone_id, MAX(zone_area_m2) AS area_m2 FROM zone_metrics GROUP BY zone_id;",
            conn,
        )
        det_zones = pd.read_sql_query(
            "SELECT DISTINCT zone_id FROM detections WHERE zone_id IS NOT NULL;",
            conn,
        )
        conn.close()

        for _, row in zm_df.iterrows():
            zid = row["zone_id"]
            if zid and row["area_m2"]:
                entry = zone_map.setdefault(
                    zid,
                    {
                        "zone_id": zid,
                        "area_m2": float(row["area_m2"]),
                        "length_m": ZONE_DEFAULTS.get(zid, {}).get("length_m", DEFAULT_LENGTH_M),
                        "polygon": None,
                        "is_calibrated": True,
                    },
                )
                entry["area_m2"] = float(row["area_m2"])

        for _, row in det_zones.iterrows():
            zid = row["zone_id"]
            if zid and zid not in zone_map:
                zone_map[zid] = {
                    "zone_id": zid,
                    "area_m2": DEFAULT_AREA_M2,
                    "length_m": DEFAULT_LENGTH_M,
                    "polygon": None,
                    "is_calibrated": False,
                }
    except Exception:
        pass

    return pd.DataFrame(list(zone_map.values()))


def get_dataset_time_bounds(
    db_path: Optional[str] = None, camera_id: Optional[str] = None
) -> Tuple[float, float]:
    """Return (min_timestamp_sec, max_timestamp_sec) from `detections`."""
    try:
        conn = get_db_connection(db_path)
        query = "SELECT MIN(timestamp_sec) AS min_t, MAX(timestamp_sec) AS max_t FROM detections"
        params: list[Any] = []
        if camera_id and camera_id != "ALL":
            query += " WHERE camera_id = ?"
            params.append(camera_id)
        row = conn.execute(query, params).fetchone()
        conn.close()
        if row and row["min_t"] is not None and row["max_t"] is not None:
            return float(row["min_t"]), float(row["max_t"])
    except Exception as exc:
        print(f"Error fetching time bounds: {exc}")
    return 0.0, 7200.0


def fetch_detections_dataframe(
    db_path: Optional[str] = None,
    camera_id: Optional[str] = None,
    min_ts: Optional[float] = None,
    max_ts: Optional[float] = None,
) -> pd.DataFrame:
    """Fetch filtered Schema-A rows from `detections`."""
    try:
        conn = get_db_connection(db_path)
        query = "SELECT * FROM detections WHERE 1=1"
        params: list[Any] = []

        if camera_id and camera_id != "ALL":
            query += " AND camera_id = ?"
            params.append(camera_id)
        if min_ts is not None:
            query += " AND timestamp_sec >= ?"
            params.append(float(min_ts))
        if max_ts is not None:
            query += " AND timestamp_sec <= ?"
            params.append(float(max_ts))

        query += " ORDER BY timestamp_sec ASC;"
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return df
    except Exception as exc:
        print(f"Database query error in fetch_detections_dataframe: {exc}")
        return pd.DataFrame()


def fetch_zone_metrics_dataframe(
    db_path: Optional[str] = None,
    camera_id: Optional[str] = None,
    min_ts: Optional[float] = None,
    max_ts: Optional[float] = None,
) -> pd.DataFrame:
    """Fetch filtered 10-second aggregated windows from `zone_metrics`."""
    try:
        conn = get_db_connection(db_path)
        query = "SELECT * FROM zone_metrics WHERE 1=1"
        params: list[Any] = []

        if camera_id and camera_id != "ALL":
            query += " AND camera_id = ?"
            params.append(camera_id)
        if min_ts is not None:
            query += " AND window_end_sec >= ?"
            params.append(float(min_ts))
        if max_ts is not None:
            query += " AND window_start_sec <= ?"
            params.append(float(max_ts))

        query += " ORDER BY window_start_sec ASC;"
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


def estimate_delay_sec(speed_mps: Any, length_m: float = DEFAULT_LENGTH_M) -> float:
    """Compute transit delay vs 1.3 m/s free-flow walking speed."""
    if speed_mps is None or pd.isna(speed_mps):
        return 0.0
    spd = float(speed_mps)
    return round(max(0.0, (length_m / max(spd, 0.2)) - (length_m / 1.3)), 2)


def calculate_kpis(
    df: pd.DataFrame,
    zones_config_df: Optional[pd.DataFrame] = None,
    df_zone_metrics: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Compute the 4 top dashboard KPIs from Schema-A `detections` (and `zone_metrics`):
      1. Total Footfall (and unique track count)
      2. Peak Bottleneck Zone
      3. Highest Crowd Density (people/m^2)
      4. Max & Average Transit Delay (seconds)
    """
    if df is None or df.empty:
        return {
            "total_footfall": 0,
            "unique_tracks": 0,
            "peak_bottleneck_zone": "N/A (No Data)",
            "highest_crowd_density": None,
            "is_density_calibrated": False,
            "density_display": "N/A (No Data)",
            "max_transit_delay_sec": 0.0,
            "avg_transit_delay_sec": 0.0,
            "avg_speed_mps": 0.0,
            "has_data": False,
        }

    total_footfall = int(len(df))
    unique_tracks = int(df["track_id"].dropna().nunique()) if "track_id" in df.columns else total_footfall

    if zones_config_df is None or zones_config_df.empty:
        zones_config_df = get_zone_configurations()

    area_lookup: Dict[str, float] = {}
    length_lookup: Dict[str, float] = {}
    if not zones_config_df.empty:
        for _, zr in zones_config_df.iterrows():
            area_lookup[str(zr["zone_id"])] = float(zr.get("area_m2", DEFAULT_AREA_M2) or DEFAULT_AREA_M2)
            length_lookup[str(zr["zone_id"])] = float(zr.get("length_m", DEFAULT_LENGTH_M) or DEFAULT_LENGTH_M)

    work_df = df.copy()
    work_df["zone_id"] = work_df["zone_id"].fillna("Unassigned")
    work_df["est_delay_sec"] = work_df.apply(
        lambda r: estimate_delay_sec(
            r.get("speed_mps"),
            length_lookup.get(str(r["zone_id"]), DEFAULT_LENGTH_M),
        ),
        axis=1,
    )

    zone_counts = work_df["zone_id"].value_counts()

    # Use zone_metrics if populated for the active scope, else derive from detections
    use_zm = df_zone_metrics is not None and not df_zone_metrics.empty
    if use_zm:
        zm = df_zone_metrics.copy()
        zm["zone_id"] = zm["zone_id"].fillna("Unassigned")
        zm_assigned = zm[zm["zone_id"] != "Unassigned"]
        zm_kpi = zm_assigned if not zm_assigned.empty else zm
        zone_avg_delays = zm_kpi.groupby("zone_id")["avg_delay_sec"].mean().to_dict()
        max_delay = round(float(zm_kpi["avg_delay_sec"].max()), 1)
        avg_delay = round(float(zm_kpi["avg_delay_sec"].mean()), 1)
        highest_density = round(float(zm_kpi["density_ppm2"].max()), 3)
        valid_zm_spd = zm_kpi["avg_speed_mps"].dropna()
        avg_speed = round(float(valid_zm_spd.mean()), 2) if not valid_zm_spd.empty else 0.0
    else:
        assigned_df = work_df[work_df["zone_id"] != "Unassigned"]
        kpi_df = assigned_df if not assigned_df.empty else work_df
        zone_avg_delays = kpi_df.groupby("zone_id")["est_delay_sec"].mean().to_dict()
        max_delay = round(float(kpi_df["est_delay_sec"].max()), 1)
        avg_delay = round(float(kpi_df["est_delay_sec"].mean()), 1)
        valid_spd = kpi_df["speed_mps"].dropna() if "speed_mps" in kpi_df.columns else pd.Series(dtype=float)
        avg_speed = round(float(valid_spd.mean()), 2) if not valid_spd.empty else 0.0

        zone_densities = []
        for zid, cnt in zone_counts.items():
            if str(zid) == "Unassigned" and not assigned_df.empty:
                continue
            area = area_lookup.get(str(zid), DEFAULT_AREA_M2)
            if area > 0:
                if "track_id" in work_df.columns:
                    z_tracks = work_df.loc[work_df["zone_id"] == zid, "track_id"].dropna().nunique()
                    hc = int(z_tracks) if z_tracks > 0 else int(cnt)
                else:
                    hc = int(cnt)
                zone_densities.append(hc / area)
        highest_density = round(max(zone_densities), 3) if zone_densities else None

    # Bottleneck score prioritizes genuine congestion (transit delay + slow speed + unique headcount)
    has_assigned_zones = any(str(zid) != "Unassigned" for zid in zone_counts.index)
    zone_avg_speeds = (
        work_df.groupby("zone_id")["speed_mps"].mean().to_dict()
        if "speed_mps" in work_df.columns
        else {}
    )
    zone_unique_tracks = (
        work_df.groupby("zone_id")["track_id"].nunique().to_dict()
        if "track_id" in work_df.columns
        else {}
    )
    combined_scores = {}
    for zid, cnt in zone_counts.items():
        if has_assigned_zones and str(zid) == "Unassigned":
            continue
        dly = float(zone_avg_delays.get(zid, 0.0) or 0.0)
        spd = float(zone_avg_speeds.get(zid, 1.3) or 1.3)
        hc = float(zone_unique_tracks.get(zid, cnt) or cnt)
        combined_scores[str(zid)] = (1.0 + dly) * (hc / max(spd, 0.2))

    peak_zone = max(combined_scores.items(), key=lambda x: x[1])[0] if combined_scores else "None"
    if peak_zone in zone_avg_speeds and pd.notna(zone_avg_speeds[peak_zone]):
        avg_speed = round(float(zone_avg_speeds[peak_zone]), 2)
    is_calibrated = highest_density is not None
    density_display = f"{highest_density:.3f} people/m²" if is_calibrated else "Uncalibrated"

    return {
        "total_footfall": total_footfall,
        "unique_tracks": unique_tracks,
        "peak_bottleneck_zone": peak_zone,
        "highest_crowd_density": highest_density,
        "is_density_calibrated": is_calibrated,
        "density_display": density_display,
        "max_transit_delay_sec": max_delay,
        "avg_transit_delay_sec": avg_delay,
        "avg_speed_mps": avg_speed,
        "has_data": True,
    }


def compute_gaussian_kde_heatmap(
    df: pd.DataFrame,
    grid_res: int = 100,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """
    Compute 2D Gaussian KDE over metric floor coordinates (`floor_x`, `floor_y`).
    Automatically scales `x_range` and `y_range` to the observed metric bounds
    when not explicitly supplied, and supports 1-2 detections per frame via an
    isotropic 2D Gaussian kernel fallback.
    """
    if df is None or df.empty or "floor_x" not in df.columns or "floor_y" not in df.columns:
        return {
            "success": False,
            "message": "No detections available for thermal view.",
            "X": None,
            "Y": None,
            "Z": None,
            "x_range": x_range or (0.0, 20.0),
            "y_range": y_range or (0.0, 15.0),
            "sample_count": 0,
        }

    valid = df[["floor_x", "floor_y"]].dropna()
    x_vals = valid["floor_x"].values.astype(float)
    y_vals = valid["floor_y"].values.astype(float)

    if len(x_vals) == 0:
        return {
            "success": False,
            "message": "No valid (floor_x, floor_y) pairs.",
            "X": None,
            "Y": None,
            "Z": None,
            "x_range": x_range or (0.0, 20.0),
            "y_range": y_range or (0.0, 15.0),
            "sample_count": 0,
        }

    if x_range is None:
        xmin, xmax = float(x_vals.min()), float(x_vals.max())
        pad_x = max(1.0, (xmax - xmin) * 0.15)
        x_range = (min(0.0, xmin - pad_x) if xmin >= 0 else xmin - pad_x, xmax + pad_x)
    if y_range is None:
        ymin, ymax = float(y_vals.min()), float(y_vals.max())
        pad_y = max(1.0, (ymax - ymin) * 0.15)
        y_range = (min(0.0, ymin - pad_y) if ymin >= 0 else ymin - pad_y, ymax + pad_y)

    try:
        xi = np.linspace(x_range[0], x_range[1], grid_res)
        yi = np.linspace(y_range[0], y_range[1], grid_res)
        Xi, Yi = np.meshgrid(xi, yi)

        Zi = None
        if len(x_vals) >= 3 and (np.var(x_vals) >= 1e-4 or np.var(y_vals) >= 1e-4):
            try:
                coords = np.vstack([x_vals, y_vals])
                kde = gaussian_kde(coords, bw_method="scott")
                Zi = kde(np.vstack([Xi.ravel(), Yi.ravel()])).reshape(Xi.shape)
            except Exception:
                Zi = None

        if Zi is None:
            # Isotropic 2D Gaussian thermal kernel fallback for 1-2 or collinear detections on a frame
            span = max(x_range[1] - x_range[0], y_range[1] - y_range[0], 1.0)
            sigma = max(0.75, span * 0.06)
            Zi = np.zeros_like(Xi, dtype=float)
            for px, py in zip(x_vals, y_vals):
                Zi += np.exp(-(((Xi - px) ** 2 + (Yi - py) ** 2) / (2.0 * sigma ** 2)))

        z_min, z_max = float(Zi.min()), float(Zi.max())
        Zi_norm = (Zi - z_min) / (z_max - z_min) if z_max > z_min else np.zeros_like(Zi)

        return {
            "success": True,
            "message": "Gaussian KDE computed.",
            "X": Xi,
            "Y": Yi,
            "Z": Zi_norm,
            "x_range": x_range,
            "y_range": y_range,
            "sample_count": len(x_vals),
        }
    except Exception as exc:
        return {
            "success": False,
            "message": f"KDE calculation error: {exc}",
            "X": None,
            "Y": None,
            "Z": None,
            "x_range": x_range,
            "y_range": y_range,
            "sample_count": len(x_vals),
        }


def format_bbox_json(bbox_raw: Any) -> str:
    """Format Schema-A `bbox_json` cleanly for UI cards."""
    if not bbox_raw:
        return "N/A"
    if isinstance(bbox_raw, str):
        try:
            d = json.loads(bbox_raw)
        except Exception:
            return bbox_raw
    elif isinstance(bbox_raw, dict):
        d = bbox_raw
    else:
        return str(bbox_raw)

    if all(k in d for k in ("x1", "y1", "x2", "y2")):
        conf = f" ({d['conf']:.2f})" if "conf" in d else ""
        return f"[{int(round(d['x1']))}, {int(round(d['y1']))}, {int(round(d['x2']))}, {int(round(d['y2']))}]{conf}"
    return str(d)


def get_visual_evidence_gallery_data(
    df: pd.DataFrame,
    limit: int = 8,
    highlight_zone: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build visual evidence card metadata from Schema-A `detections` rows."""
    if df is None or df.empty:
        return []

    target_df = df.copy()
    target_df["zone_id"] = target_df["zone_id"].fillna("Unassigned")
    if highlight_zone:
        matched = target_df[target_df["zone_id"].str.lower() == highlight_zone.lower()]
        if not matched.empty:
            target_df = matched

    # Prioritize slowest / occluded detections
    if "speed_mps" in target_df.columns:
        target_df = target_df.sort_values(by="speed_mps", ascending=True, na_position="last")

    evidence_records: List[Dict[str, Any]] = []
    for _, row in target_df.head(limit).iterrows():
        crop_p = row.get("crop_path")
        if isinstance(crop_p, str):
            crop_p = crop_p.replace("\\", "/")
        valid_crop = crop_p if (crop_p and os.path.exists(crop_p)) else None

        evidence_records.append(
            {
                "detection_id": row.get("id", 0),
                "camera_id": row.get("camera_id", "unknown"),
                "timestamp_sec": row.get("timestamp_sec", 0.0),
                "zone_id": row.get("zone_id", "Unassigned"),
                "bbox_json": row.get("bbox_json"),
                "bbox_str": format_bbox_json(row.get("bbox_json")),
                "speed_mps": row.get("speed_mps"),
                "is_occluded": int(row.get("is_occluded") or 0),
                "crop_path": valid_crop,
            }
        )

    return evidence_records
