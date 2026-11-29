"""
Campus Vision AI - Database Management Module
Handles SQLite connection, schema initialization, indexes, data ingestion,
and synthetic demonstration dataset seeding with clear provenance tracking.
"""

import os
import sqlite3
import datetime
from typing import Optional, List, Dict, Any, Tuple
import pandas as pd

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "campus_vision.db")

def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Establish and return a connection to the SQLite database.
    Ensures the parent directory exists and enables foreign keys and WAL mode.
    """
    path = db_path or DEFAULT_DB_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    # Enable WAL mode for high concurrency in surveillance dashboards
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
    except sqlite3.Error:
        pass
    return conn

def init_db(db_path: Optional[str] = None) -> None:
    """
    Initialize SQLite database tables, indexes, and static zone/camera metadata.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    # Table 1: Detections Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        camera_id TEXT NOT NULL,
        timestamp_sec INTEGER NOT NULL,
        timestamp_iso TEXT NOT NULL,
        floor_x REAL NOT NULL,
        floor_y REAL NOT NULL,
        bbox_x1 REAL,
        bbox_y1 REAL,
        bbox_x2 REAL,
        bbox_y2 REAL,
        zone TEXT NOT NULL,
        crowd_count INTEGER DEFAULT 1,
        transit_delay_sec REAL DEFAULT 0.0,
        image_path TEXT,
        crop_path TEXT,
        occlusion_level TEXT DEFAULT 'None',
        is_synthetic INTEGER DEFAULT 1,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Indexes for fast filtering and time-series aggregation
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_detections_cam_time ON detections(camera_id, timestamp_sec);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_detections_zone ON detections(zone);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_detections_time ON detections(timestamp_sec);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_detections_synthetic ON detections(is_synthetic);")

    # Table 2: Registered Cameras Metadata
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS cameras (
        camera_id TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        location_zone TEXT NOT NULL,
        fov_degrees REAL,
        mount_type TEXT,
        resolution TEXT,
        stream_url TEXT,
        status TEXT DEFAULT 'STANDBY',
        is_active INTEGER DEFAULT 1
    );
    """)

    # Table 3: Campus Zones & Spatial Calibration Configuration
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS zones_config (
        zone_id TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        x_min REAL NOT NULL,
        x_max REAL NOT NULL,
        y_min REAL NOT NULL,
        y_max REAL NOT NULL,
        calibrated_area_sqm REAL NOT NULL,
        normal_capacity INTEGER NOT NULL,
        is_calibrated INTEGER DEFAULT 1
    );
    """)

    # Populate baseline cameras if empty
    cursor.execute("SELECT COUNT(*) FROM cameras;")
    if cursor.fetchone()[0] == 0:
        cursor.executemany("""
        INSERT INTO cameras (camera_id, display_name, location_zone, fov_degrees, mount_type, resolution, status, is_active)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            ("CAM_01_DOME_70DEG", "Central Dome Cam (Intersection)", "Intersection_A", 70.0, "Ceiling Dome", "1920x1080", "STANDBY", 1),
            ("CAM_02_WALL_20DEG", "North Wall Cam (Corridor)", "Corridor_North", 20.0, "Wall Mount", "1920x1080", "STANDBY", 1)
        ])

    # Populate baseline zones if empty
    cursor.execute("SELECT COUNT(*) FROM zones_config;")
    if cursor.fetchone()[0] == 0:
        cursor.executemany("""
        INSERT INTO zones_config (zone_id, display_name, x_min, x_max, y_min, y_max, calibrated_area_sqm, normal_capacity, is_calibrated)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            ("Intersection_A", "Central Hallway Intersection A", 30.0, 65.0, 30.0, 65.0, 45.0, 35, 1),
            ("Corridor_North", "North Academic Corridor", 35.0, 65.0, 65.0, 95.0, 60.0, 50, 1),
            ("Dining_Hall", "Dining Hall West Entrance", 65.0, 95.0, 10.0, 45.0, 120.0, 100, 1)
        ])

    conn.commit()
    conn.close()

def seed_synthetic_data(db_path: Optional[str] = None, force: bool = False, count: int = 450) -> int:
    """
    Seed realistic demonstration records for the hackathon scenario.
    Simulates a 1:00 PM college lunch break (13:00 to 13:30, i.e., 46800 to 48600 sec of day).
    Models heavy congestion and high transit delays at Intersection_A between 13:10 and 13:20.
    All records are marked with is_synthetic=1 so they are never confused with real camera data.
    """
    import random
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    if not force:
        cursor.execute("SELECT COUNT(*) FROM detections WHERE is_synthetic = 1;")
        existing = cursor.fetchone()[0]
        if existing > 0:
            conn.close()
            return existing

    # Delete existing synthetic records if force=True
    if force:
        cursor.execute("DELETE FROM detections WHERE is_synthetic = 1;")
        conn.commit()

    base_time_sec = 46800  # 13:00:00
    end_time_sec = 48600   # 13:30:00

    crop_options = [
        "assets/images/crop_person_1.jpg",
        "assets/images/crop_person_2.jpg",
        "assets/images/crop_person_3.jpg",
        "assets/images/crop_person_4.jpg",
        "assets/images/crop_person_5.jpg",
        "assets/images/crop_person_6.jpg",
    ]

    records = []
    random.seed(42)

    for i in range(count):
        # Time distribution: peak between 13:08 and 13:22 (47280 to 48120)
        # Using a mixture distribution to simulate lunch rush peak
        if random.random() < 0.65:
            # Peak rush around 13:15
            t = int(random.gauss(47700, 260))
            t = max(base_time_sec, min(end_time_sec, t))
        else:
            t = random.randint(base_time_sec, end_time_sec)

        # Convert to HH:MM:SS format on 2026-11-29
        hours = t // 3600
        minutes = (t % 3600) // 60
        seconds = t % 60
        timestamp_iso = f"2026-11-29T{hours:02d}:{minutes:02d}:{seconds:02d}"

        # Zone selection biased towards Intersection_A during peak
        is_peak = (47400 <= t <= 48000)  # 13:10 to 13:20
        if is_peak:
            zone_weights = [0.60, 0.20, 0.20]  # Intersection_A, Corridor_North, Dining_Hall
        else:
            zone_weights = [0.35, 0.35, 0.30]

        zone = random.choices(["Intersection_A", "Corridor_North", "Dining_Hall"], weights=zone_weights)[0]

        # Camera selection according to zone
        if zone == "Intersection_A":
            camera_id = "CAM_01_DOME_70DEG"
            floor_x = random.gauss(48.0, 5.5)
            floor_y = random.gauss(48.0, 5.5)
            floor_x = max(31.0, min(64.0, floor_x))
            floor_y = max(31.0, min(64.0, floor_y))
            # Transit delay: during peak rush in bottleneck intersection, transit delays spike up to 45-75s
            if is_peak:
                transit_delay = round(random.uniform(38.0, 72.5), 1)
                occlusion = random.choices(["Medium", "High", "Low"], weights=[0.45, 0.35, 0.20])[0]
            else:
                transit_delay = round(random.uniform(8.0, 25.0), 1)
                occlusion = random.choices(["None", "Low", "Medium"], weights=[0.60, 0.30, 0.10])[0]
            img_path = "assets/images/cam_01_frame.jpg"

        elif zone == "Corridor_North":
            camera_id = random.choice(["CAM_01_DOME_70DEG", "CAM_02_WALL_20DEG"])
            floor_x = random.gauss(49.0, 5.0)
            floor_y = random.gauss(78.0, 7.0)
            floor_x = max(36.0, min(64.0, floor_x))
            floor_y = max(66.0, min(94.0, floor_y))
            transit_delay = round(random.uniform(5.0, 22.0), 1)
            occlusion = random.choices(["None", "Low", "Medium"], weights=[0.70, 0.20, 0.10])[0]
            img_path = "assets/images/cam_02_frame.jpg" if camera_id == "CAM_02_WALL_20DEG" else "assets/images/cam_01_frame.jpg"

        else:  # Dining_Hall
            camera_id = "CAM_02_WALL_20DEG"
            floor_x = random.gauss(78.0, 6.5)
            floor_y = random.gauss(28.0, 7.5)
            floor_x = max(66.0, min(94.0, floor_x))
            floor_y = max(11.0, min(44.0, floor_y))
            transit_delay = round(random.uniform(12.0, 32.0), 1)
            occlusion = random.choices(["None", "Low", "Medium", "High"], weights=[0.40, 0.30, 0.20, 0.10])[0]
            img_path = "assets/images/cam_02_frame.jpg"

        # Bounding box in normalized coordinates (0-1000)
        bx1 = random.randint(200, 700)
        by1 = random.randint(150, 600)
        bw = random.randint(60, 110)
        bh = random.randint(140, 220)
        bx2 = bx1 + bw
        by2 = by1 + bh

        crop_p = random.choice(crop_options)

        records.append((
            camera_id,
            t,
            timestamp_iso,
            round(floor_x, 2),
            round(floor_y, 2),
            bx1, by1, bx2, by2,
            zone,
            1,
            transit_delay,
            img_path,
            crop_p,
            occlusion,
            1  # is_synthetic = 1
        ))

    cursor.executemany("""
    INSERT INTO detections (
        camera_id, timestamp_sec, timestamp_iso, floor_x, floor_y,
        bbox_x1, bbox_y1, bbox_x2, bbox_y2, zone, crowd_count,
        transit_delay_sec, image_path, crop_path, occlusion_level, is_synthetic
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, records)

    conn.commit()
    conn.close()
    return len(records)

def insert_detection(record: Dict[str, Any], db_path: Optional[str] = None) -> int:
    """
    Insert a real or pipeline detection event into the SQLite database.
    Designed for real CCTV ingestion workers.
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO detections (
        camera_id, timestamp_sec, timestamp_iso, floor_x, floor_y,
        bbox_x1, bbox_y1, bbox_x2, bbox_y2, zone, crowd_count,
        transit_delay_sec, image_path, crop_path, occlusion_level, is_synthetic
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, (
        record.get("camera_id"),
        int(record.get("timestamp_sec", 0)),
        record.get("timestamp_iso", datetime.datetime.now().isoformat()),
        float(record.get("floor_x", 0.0)),
        float(record.get("floor_y", 0.0)),
        record.get("bbox_x1"),
        record.get("bbox_y1"),
        record.get("bbox_x2"),
        record.get("bbox_y2"),
        record.get("zone", "Unassigned"),
        int(record.get("crowd_count", 1)),
        float(record.get("transit_delay_sec", 0.0)),
        record.get("image_path"),
        record.get("crop_path"),
        record.get("occlusion_level", "None"),
        int(record.get("is_synthetic", 0))  # defaults to 0 (real detection)
    ))
    new_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return new_id

def get_data_provenance_summary(db_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Retrieve statistics on data provenance (real vs synthetic detections).
    """
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("""
    SELECT 
        COUNT(*) as total,
        SUM(CASE WHEN is_synthetic = 0 THEN 1 ELSE 0 END) as real_count,
        SUM(CASE WHEN is_synthetic = 1 THEN 1 ELSE 0 END) as synthetic_count
    FROM detections;
    """)
    row = cursor.fetchone()
    conn.close()
    return {
        "total_records": row["total"] if row and row["total"] else 0,
        "real_detections": row["real_count"] if row and row["real_count"] else 0,
        "synthetic_detections": row["synthetic_count"] if row and row["synthetic_count"] else 0
    }

if __name__ == "__main__":
    init_db()
    count = seed_synthetic_data(force=True)
    stats = get_data_provenance_summary()
    print(f"Database initialized. Seeded {count} records. Provenance summary: {stats}")
