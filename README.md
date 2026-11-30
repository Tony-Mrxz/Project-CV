# Campus Vision AI — Footfall Density & Congestion Heatmapping

> **21st HackAP Hackathon (Problem Track 5)** — End-to-end camera-agnostic video AI pipeline for CCTV degradation simulation, LAB-CLAHE shadow normalization, 2D metric homography projection, `YOLOv11n-pose` + `ByteTrack` occlusion-aware tracking, SQLite analytics, local Ollama Text-to-SQL RAG, and Streamlit operator dashboard.

---

## Architecture

```text
Project-CV/
├── 1_ingestion/
│   ├── ingest_video.py          # Direct MP4 video insert + auto-calibration + pipeline runner
│   ├── simulate.py              # Perspective skew + synthetic shadows + low-FPS decimation
│   ├── preprocess.py            # LAB-CLAHE shadow normalization (enhance_frame, FrameLoader)
│   └── calibrate_homography.py  # 4-point CCTV -> true-meter homography (.npy) & zones (.json)
├── 2_cv_engine/
│   └── tracker_pipeline.py      # YOLOv11n-pose + ByteTrack, occlusion foot estimation, SQLite writer
├── 3_rag_backend/
│   ├── __init__.py
│   └── query_engine.py          # Local Ollama (qwen2.5:7b) Text-to-SQL + zero-hallucination guardrails
├── 4_dashboard/
│   ├── app.py                   # Streamlit operator console
│   └── components/              # Sidebar, KPI cards, CCTV preview, 2D KDE heatmap, charts, RAG panel
├── utils/
│   ├── database.py              # Schema A SQLite helpers (detections & zone_metrics)
│   ├── analytics.py             # KPIs, 2D Gaussian KDE, zone breakdown & evidence gallery helpers
│   └── generate_assets.py       # Synthetic preview asset generator
├── shared_db.py                 # Canonical Schema A initializer & --seed generator
└── requirements.txt
```

---

## Database Schema (Schema A — `data/campus_vision.db`)

- **`detections`**: `id`, `camera_id`, `timestamp_sec`, `track_id`, `floor_x`, `floor_y`, `speed_mps`, `zone_id`, `is_occluded`, `bbox_json`, `crop_path`
- **`zone_metrics`**: `id`, `camera_id`, `window_start_sec`, `window_end_sec`, `zone_id`, `zone_area_m2`, `headcount`, `density_ppm2`, `avg_speed_mps`, `avg_delay_sec`, `sample_crop_path`

---

## Quick Start

```powershell
pip install -r requirements.txt

# 1. Initialize / seed database (optional demo data)
python shared_db.py --seed

# 2. Simulate degraded CCTV & calibrate metric homography
python 1_ingestion/simulate.py --input data/videos/clean.mp4 --output data/videos/cam01.mp4 --cam_id cam01
python 1_ingestion/calibrate_homography.py --video data/videos/cam01.mp4 --cam_id cam01 --output_dir data --metric_coords "0,0 10,0 10,8 0,8"

# 3. Run CV tracking (auto-applies LAB-CLAHE from 1_ingestion/preprocess.py)
python 2_cv_engine/tracker_pipeline.py --camera-id cam01 --source data/videos/cam01.mp4 --data-dir data --model yolo11n-pose.pt

# 4. Aggregate 10s zone metrics & query via local Ollama (qwen2.5:7b)
python 3_rag_backend/query_engine.py --aggregate --db data/campus_vision.db
python 3_rag_backend/query_engine.py --ask "Which zone had the worst crowding?" --db data/campus_vision.db

# 5. Launch Streamlit dashboard
streamlit run 4_dashboard/app.py
```

---

## Inserting & Testing MP4 CCTV Videos

You can directly insert and process any `.mp4` video file through the entire pipeline:

### Method 1: Via CLI (`1_ingestion/ingest_video.py`)

```powershell
# Ingest and process an MP4 video (auto-calibrates homography, runs tracking, aggregates metrics)
python 1_ingestion/ingest_video.py --video data/videos/my_cctv.mp4 --cam_id cam_custom01

# Process with a frame limit (e.g. 200 frames for quick testing)
python 1_ingestion/ingest_video.py --video data/videos/my_cctv.mp4 --cam_id cam_custom01 --max-frames 200

# Interactive calibration (manually click 4 floor corners using the OpenCV GUI)
python 1_ingestion/ingest_video.py --video data/videos/my_cctv.mp4 --cam_id cam_custom01 --interactive
```

### Method 2: Via Streamlit Dashboard

1. Launch the operator console:
   ```powershell
   streamlit run 4_dashboard/app.py
   ```
2. In the sidebar under **"📥 Insert MP4 Video Feed"**:
   - Choose or drag-and-drop your `.mp4` video file.
   - Assign a Camera Channel ID (e.g. `cam_hallway_01`).
   - Click **"🚀 Process & Ingest MP4"**.
   - The dashboard runs calibration, tracking, and aggregation, then automatically refreshes with the new camera feed, KDE heatmap, and telemetry.
