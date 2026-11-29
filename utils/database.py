"""
utils/database.py
-----------------
Schema-A SQLite helpers for Campus Vision AI (`data/campus_vision.db`).
Aligns strictly with `shared_db.py`, `2_cv_engine/tracker_pipeline.py`,
and `3_rag_backend/query_engine.py`.
"""

from __future__ import annotations

import json
import os
import sqlite3
from typing import Any, Dict, Optional

DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "campus_vision.db",
)

CREATE_DETECTIONS_DDL = """
CREATE TABLE IF NOT EXISTS detections (
    id            INTEGER PRIMARY KEY,
    camera_id     TEXT,
    timestamp_sec REAL,
    track_id      INTEGER,
    floor_x       REAL,
    floor_y       REAL,
    speed_mps     REAL,
    zone_id       TEXT,
    is_occluded   INTEGER,
    bbox_json     TEXT,
    crop_path     TEXT
);
"""

CREATE_ZONE_METRICS_DDL = """
CREATE TABLE IF NOT EXISTS zone_metrics (
    id               INTEGER PRIMARY KEY,
    camera_id        TEXT,
    window_start_sec REAL,
    window_end_sec   REAL,
    zone_id          TEXT,
    zone_area_m2     REAL,
    headcount        INTEGER,
    density_ppm2     REAL,
    avg_speed_mps    REAL,
    avg_delay_sec    REAL,
    sample_crop_path TEXT
);
"""


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Open a SQLite connection to Schema-A `campus_vision.db` in WAL mode."""
    path = db_path or DEFAULT_DB_PATH
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
    except sqlite3.Error:
        pass
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create Schema-A `detections` and `zone_metrics` tables if missing."""
    conn = get_db_connection(db_path)
    conn.execute(CREATE_DETECTIONS_DDL)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_detections_cam_ts ON detections (camera_id, timestamp_sec);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_detections_zone_id ON detections (zone_id);"
    )
    conn.execute(CREATE_ZONE_METRICS_DDL)
    conn.commit()
    conn.close()


def seed_synthetic_data(db_path: Optional[str] = None, force: bool = False) -> int:
    """
    Seed Schema-A demo data using `shared_db.seed_db` ONLY when `detections`
    is completely empty (or `force=True`). Never overwrites existing rows from
    `shared_db.py` or `tracker_pipeline.py`.
    """
    init_db(db_path)
    conn = get_db_connection(db_path)
    existing = conn.execute("SELECT COUNT(*) FROM detections;").fetchone()[0]
    if existing > 0 and not force:
        conn.close()
        return int(existing)

    if force:
        conn.execute("DELETE FROM detections;")
        conn.execute("DELETE FROM zone_metrics;")
        conn.commit()

    import shared_db

    shared_db.seed_db(conn)
    new_count = conn.execute("SELECT COUNT(*) FROM detections;").fetchone()[0]
    conn.close()
    return int(new_count)


def insert_detection(record: Dict[str, Any], db_path: Optional[str] = None) -> int:
    """Insert a single Schema-A detection row into `detections`."""
    init_db(db_path)
    conn = get_db_connection(db_path)
    bbox_val = record.get("bbox_json")
    if bbox_val is None and all(
        k in record for k in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")
    ):
        bbox_val = json.dumps(
            {
                "x1": record["bbox_x1"],
                "y1": record["bbox_y1"],
                "x2": record["bbox_x2"],
                "y2": record["bbox_y2"],
            }
        )

    crop_val = record.get("crop_path")
    if isinstance(crop_val, str):
        crop_val = crop_val.replace("\\", "/")

    cur = conn.execute(
        """
        INSERT INTO detections (
            camera_id, timestamp_sec, track_id, floor_x, floor_y,
            speed_mps, zone_id, is_occluded, bbox_json, crop_path
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            record.get("camera_id"),
            float(record.get("timestamp_sec", 0.0)),
            record.get("track_id"),
            float(record.get("floor_x", 0.0)),
            float(record.get("floor_y", 0.0)),
            record.get("speed_mps"),
            record.get("zone_id", "Unassigned"),
            int(record.get("is_occluded", 0)),
            bbox_val,
            crop_val,
        ),
    )
    row_id = int(cur.lastrowid)
    conn.commit()
    conn.close()
    return row_id


def get_data_provenance_summary(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Retrieve Schema-A summary diagnostics from `detections` and `zone_metrics`."""
    try:
        conn = get_db_connection(db_path)
        det_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_records,
                COUNT(DISTINCT camera_id) AS camera_count,
                SUM(CASE WHEN is_occluded = 1 THEN 1 ELSE 0 END) AS occluded_count,
                SUM(CASE WHEN is_occluded = 0 THEN 1 ELSE 0 END) AS clear_count
            FROM detections;
            """
        ).fetchone()
        zm_count = conn.execute("SELECT COUNT(*) FROM zone_metrics;").fetchone()[0]
        conn.close()
        return {
            "total_records": int(det_row["total_records"] or 0),
            "camera_count": int(det_row["camera_count"] or 0),
            "occluded_count": int(det_row["occluded_count"] or 0),
            "clear_count": int(det_row["clear_count"] or 0),
            "zone_metrics_windows": int(zm_count or 0),
            "connected": True,
        }
    except Exception:
        return {
            "total_records": 0,
            "camera_count": 0,
            "occluded_count": 0,
            "clear_count": 0,
            "zone_metrics_windows": 0,
            "connected": False,
        }
