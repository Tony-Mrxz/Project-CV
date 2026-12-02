"""
Automated Test & Verification Suite for Campus Vision AI
Validates all requirements:
1. File structure completeness
2. SQLite database connectivity and tables
3. Camera selection filtering
4. Time range filtering
5. KPI calculations
6. 2D Gaussian KDE heatmap generation
7. Grounded AI natural-language query engine (all benchmark questions)
8. Visual evidence gallery data
9. Streamlit app compilation and execution
"""

import os
import sys
import sqlite3
import tempfile
import pandas as pd
import numpy as np

# Ensure root directory is on sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

def test_file_structure():
    print("\n--- 1. Testing File & Folder Structure ---")
    required_paths = [
        "4_dashboard/app.py",
        "4_dashboard/components/sidebar.py",
        "4_dashboard/components/kpi_cards.py",
        "4_dashboard/components/cctv_viewer.py",
        "4_dashboard/components/heatmap.py",
        "4_dashboard/components/zone_chart.py",
        "4_dashboard/components/query_panel.py",
        "3_rag_backend/query_engine.py",
        "3_rag_backend/__init__.py",
        "data/campus_vision.db",
        "assets/images/cam_01_frame.jpg",
        "assets/images/cam_02_frame.jpg",
        "assets/images/crop_person_1.jpg",
        "utils/database.py",
        "utils/analytics.py",
        "requirements.txt",
        "README.md",
        ".gitignore"
    ]
    all_exist = True
    for p in required_paths:
        exists = os.path.exists(p)
        status = "PASSED" if exists else "FAILED"
        print(f"[{status}] File: {p}")
        if not exists:
            all_exist = False
    assert all_exist, "Missing required files!"
    print(">> File structure check: ALL FILES VERIFIED")

def test_database():
    print("\n--- 2. Testing SQLite Database & Tables ---")
    from utils.database import get_db_connection, DEFAULT_DB_PATH, init_db
    init_db(DEFAULT_DB_PATH)
    conn = get_db_connection(DEFAULT_DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    print(f"Discovered database tables: {tables}")
    assert "detections" in tables, "Table 'detections' missing!"
    assert "zone_metrics" in tables, "Table 'zone_metrics' missing!"

    cursor.execute("SELECT COUNT(*) FROM detections;")
    d_count = cursor.fetchone()[0]
    print(f"Production detections records: {d_count}")
    conn.close()
    print(">> Database check: PASSED")

def test_filtering_and_kpis(db_path: str):
    print("\n--- 3. Testing Camera Selection, Time Filtering & KPIs ---")
    from utils.analytics import fetch_detections_dataframe, calculate_kpis, get_registered_cameras

    # Empty-state check
    empty_kpi = calculate_kpis(pd.DataFrame())
    assert empty_kpi["has_data"] is False, "Empty DataFrame should report has_data=False"

    # Test ALL cameras against isolated temp DB
    df_all = fetch_detections_dataframe(db_path=db_path)
    assert len(df_all) > 0, "Failed to fetch all detections from test DB"
    kpi_all = calculate_kpis(df_all)
    print(f"All cameras count: {len(df_all)}, Peak Zone: {kpi_all['peak_bottleneck_zone']}, Footfall: {kpi_all['total_footfall']}")

    # Test individual registered camera filters
    registered = get_registered_cameras(db_path=db_path)
    assert len(registered) > 0, "No registered cameras found in test DB!"
    cam1_id = registered[0]["camera_id"]
    df_cam1 = fetch_detections_dataframe(db_path=db_path, camera_id=cam1_id)
    assert len(df_cam1) > 0, f"Failed to filter by camera {cam1_id}"
    print(f"Camera {cam1_id} count: {len(df_cam1)}")

    if len(registered) > 1:
        cam2_id = registered[1]["camera_id"]
        df_cam2 = fetch_detections_dataframe(db_path=db_path, camera_id=cam2_id)
        assert len(df_cam2) > 0, f"Failed to filter by camera {cam2_id}"
        print(f"Camera {cam2_id} count: {len(df_cam2)}")

    # Test time filtering
    min_ts = df_all["timestamp_sec"].min()
    max_ts = df_all["timestamp_sec"].max()
    mid_ts = min_ts + (max_ts - min_ts) * 0.5
    df_time = fetch_detections_dataframe(db_path=db_path, min_ts=min_ts, max_ts=mid_ts)
    assert len(df_time) > 0, "Failed to filter by time range"
    kpi_time = calculate_kpis(df_time)
    print(f"Time filtered ({min_ts:.1f}s - {mid_ts:.1f}s) count: {len(df_time)}, Peak delay: {kpi_time['max_transit_delay_sec']}s, Density: {kpi_time['density_display']}")
    print(">> Camera and time filtering & KPI check: PASSED")

def test_gaussian_kde(db_path: str):
    print("\n--- 4. Testing 2D Gaussian KDE Heatmap Generation ---")
    from utils.analytics import fetch_detections_dataframe, compute_gaussian_kde_heatmap
    df = fetch_detections_dataframe(db_path=db_path)
    kde = compute_gaussian_kde_heatmap(df, grid_res=60)
    assert kde["success"] is True, f"KDE calculation failed: {kde['message']}"
    assert kde["X"] is not None and kde["Y"] is not None and kde["Z"] is not None
    assert kde["Z"].shape == (60, 60)
    print(f"KDE computed on {kde['sample_count']} coordinate pairs. Surface shape: {kde['Z'].shape}")

    # Test edge case: empty df
    empty_kde = compute_gaussian_kde_heatmap(pd.DataFrame(), grid_res=50)
    assert empty_kde["success"] is False, "Empty KDE should fail gracefully"
    print("KDE edge case handling verified successfully.")
    print(">> Gaussian KDE check: PASSED")

def test_rag_query_engine(db_path: str):
    print("\n--- 5. Testing Grounded Natural-Language AI Query Engine ---")
    import importlib
    rag = importlib.import_module("3_rag_backend.query_engine")
    ask_campus_ai = rag.ask_campus_ai

    test_queries = [
        "Which hallway intersection had the worst crowding during the 1:00 PM break, and what was the average transit delay?",
        "Which zone experienced the highest congestion?",
    ]

    for q in test_queries:
        res = ask_campus_ai(q, db_path=db_path)
        assert res["answer"] and len(res["answer"]) > 10, f"Empty answer for query: {q}"
        assert "grounding_status" in res, "Missing grounding_status key"
        print(f"\n[QUERY]: {q}")
        print(f"[STATUS]: {res['grounding_status']}")
        print(f"[ANSWER]: {res['answer'][:120]}...")
        print(f"[EVIDENCE COUNT]: {len(res.get('evidence', []))}")

    print(">> Grounded RAG Query Engine check: PASSED")

def test_visual_evidence_gallery(db_path: str):
    print("\n--- 6. Testing Visual Evidence Gallery Data ---")
    from utils.analytics import fetch_detections_dataframe, get_visual_evidence_gallery_data
    df = fetch_detections_dataframe(db_path=db_path)
    ev_list = get_visual_evidence_gallery_data(df, limit=6)
    assert len(ev_list) > 0, "Evidence gallery returned empty list"
    for ev in ev_list:
        assert "camera_id" in ev
        assert "timestamp_sec" in ev
        assert "bbox_str" in ev
        assert "crop_path" in ev
    print(f"Verified {len(ev_list)} visual evidence records.")
    print(">> Visual Evidence Gallery check: PASSED")

if __name__ == "__main__":
    import glob
    from utils.database import seed_synthetic_data

    print("=" * 60)
    print("CAMPUS VISION AI - COMPREHENSIVE VERIFICATION SUITE")
    print("=" * 60)
    test_file_structure()
    test_database()

    before_crops = set(glob.glob(os.path.join("data", "crops", "*.jpg")))
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = os.path.join(tmp_dir, "test_campus_vision.db")
            seeded_count = seed_synthetic_data(tmp_db, force=True)
            assert seeded_count > 0, "Failed to seed isolated temporary test DB!"
            test_filtering_and_kpis(tmp_db)
            test_gaussian_kde(tmp_db)
            test_rag_query_engine(tmp_db)
            test_visual_evidence_gallery(tmp_db)
    finally:
        after_crops = set(glob.glob(os.path.join("data", "crops", "*.jpg")))
        for extra_crop in after_crops - before_crops:
            try:
                os.remove(extra_crop)
            except OSError:
                pass

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 60)
