<<<<<<< HEAD
# HackAP CV Pipeline 🎥

A computer vision pipeline for crowd density estimation from CCTV footage, built for **HackAP Problem 5**.

---

## 📁 Repository Structure

```
hackap-cv-pipeline/
├── simulate.py               # Replicate HackAP test conditions (skew + shadows + FPS decimation)
├── calibrate_homography.py   # Interactive GUI to calibrate CCTV → floor-plan homography
├── preprocess.py             # LAB-space CLAHE shadow-robust preprocessing
├── requirements.txt
│
├── src/
│   ├── detection/            # Person detection modules
│   ├── tracking/             # Multi-object tracking
│   └── density/              # Crowd density estimation
│
├── data/
│   ├── videos/               # Raw & simulated CCTV videos
│   ├── frames/               # Extracted frames
│   └── homographies/         # Saved homography .npy files
│
├── models/                   # Pre-trained model weights
├── configs/                  # YAML/JSON configuration files
├── notebooks/                # Jupyter notebooks for exploration
└── tests/                    # Unit tests
=======
# Campus Vision AI: Footfall Density & Congestion Heatmapping
> **Hackathon Edition — CCTV Video Analytics, Spatial Homography & Grounded RAG**

A modular, production-grade surveillance operations dashboard built with **Streamlit**, **SQLite3**, **SciPy**, and **Pillow**. Designed for college campus monitoring, security dispatch, and pedestrian flow optimization.

---

## 🏛️ Project Architecture

```
CCTV/
│
├── 4_dashboard/
│   ├── app.py                      # Main Streamlit dashboard application entry point
│   └── components/
│       ├── sidebar.py              # Ingestion mode, camera selector & time range DVR filters
│       ├── kpi_cards.py            # 4 core surveillance analytics KPI cards
│       ├── cctv_viewer.py          # Left Viewport: CCTV camera frame with bounding boxes & OSD
│       ├── heatmap.py              # Right Viewport: 2D Floorplan Gaussian KDE congestion heatmap
│       ├── zone_chart.py           # Zone-wise Congestion Analysis comparative bar chart
│       └── query_panel.py          # Grounded AI Query Panel & Visual Evidence Crop Gallery
│
├── 3_rag_backend/
│   ├── query_engine.py             # ask_campus_ai() with deterministic SQL RAG + LLM adapter
│   └── __init__.py                 # Package exports
│
├── data/
│   ├── campus_vision.db            # SQLite3 database with detections, cameras & zones schema
│   └── .mpl_cache/                 # Sandboxed Matplotlib cache
│
├── assets/
│   └── images/
│       ├── cam_01_frame.jpg        # Central Dome camera CCTV frame with detections & telemetry
│       ├── cam_02_frame.jpg        # North Wall camera CCTV frame
│       ├── crop_person_1..6.jpg    # High-resolution detection crops for evidence gallery
│       └── floorplan_blueprint.png # Campus architectural blueprint
│
├── utils/
│   ├── database.py                 # SQLite connection, schema migrations & synthetic data seeding
│   ├── analytics.py                # Gaussian KDE computation, KPIs, density & evidence retrieval
│   └── generate_assets.py          # Programmatic surveillance asset & crop generator
│
├── requirements.txt                # Python package dependencies
├── README.md                       # Comprehensive operator and hackathon documentation
└── .gitignore                      # Git exclusion rules
>>>>>>> 1414ed56f9d3300ca7a1f8eb3b34e852ef24e7c9
```

---

<<<<<<< HEAD
## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# 1. Simulate HackAP test conditions on a clean video
python simulate.py --input data/videos/clean.mp4 --output data/videos/simulated.mp4 --cam_id cam01

# 2. Calibrate homography (click 4 floor corners in each window)
python calibrate_homography.py --frame data/frames/frame_000.jpg --floorplan configs/floorplan.png --cam_id cam01
# → saves data/homography_cam01.npy

# 3. Preprocess video with shadow-robust CLAHE
python preprocess.py --input data/videos/simulated.mp4 --output data/videos/preprocessed.mp4 --mode video --show
```

---

## 🛠️ Scripts

### `simulate.py`
Replicates **HackAP Problem 5** test conditions:
- **Projective perspective skew** via `cv2.warpPerspective` (seeded, configurable `--skew_strength`)
- **Synthetic uneven ground shadows** — 2–4 sinusoidally drifting ellipses applied on the LAB L-channel
- **3–8 FPS frame decimation** — variable-rate sampling to simulate low-FPS CCTV streams

### `calibrate_homography.py`
Interactive OpenCV GUI for camera calibration:
- Click 4 floor corners on the CCTV frame
- Click 4 matching corners on a top-down floorplan (or enter metric coordinates with `--metric_coords`)
- Exports `data/homography_<cam_id>.npy` + JSON sidecar with reprojection error

### `preprocess.py`
Shadow-robust frame preprocessing:
- Converts BGR → LAB, applies CLAHE **only on the L-channel**, converts back
- Equalizes uneven illumination without distorting colour-based detection features
- Supports `image`, `video`, and `stream` (live camera) modes

---

## 📦 Requirements

- Python 3.8+
- OpenCV 4.8+
- NumPy 1.24+

```bash
pip install -r requirements.txt
```

---

## 👤 Author

**rehan2630** — HackAP 2026
=======
## ⚡ Tech Stack

- **Dashboard**: [Streamlit](https://streamlit.io/) (Dark-mode surveillance control room theme)
- **Database**: [SQLite3](https://sqlite.org/) with WAL (Write-Ahead Logging) and multi-column indexes
- **Analytics & Processing**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) (`gaussian_kde`)
- **Visualizations**: [Matplotlib](https://matplotlib.org/) & [Seaborn](https://seaborn.pydata.org/)
- **Image Processing**: [Pillow (PIL)](https://python-pillow.org/)

---

## 🚀 Installation & Setup

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12 installed on Windows, macOS, or Linux.

### 2. Environment Setup (Windows PowerShell / Command Prompt)
```powershell
# Navigate to the CCTV folder
cd c:\Users\User\OneDrive\Documents\cctv

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# Or Command Prompt:
.venv\Scripts\activate.bat

# Install required dependencies
pip install -r requirements.txt
```

*(Alternatively, if using `uv`: `uv pip install -r requirements.txt`)*

---

## 🖥️ Running the Application

Launch the Streamlit dashboard with:

```powershell
streamlit run 4_dashboard/app.py
```

Or using the virtual environment's executable directly:

```powershell
.venv\Scripts\streamlit.exe run 4_dashboard/app.py
```

The operator console will automatically launch in your default browser at `http://localhost:8501`.

---

## 🗄️ Database Structure (`data/campus_vision.db`)

The SQLite database is initialized with three primary tables:

### 1. `detections` Table
| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | `INTEGER PRIMARY KEY` | Unique detection record ID |
| `camera_id` | `TEXT` | Camera identifier (`CAM_01_DOME_70DEG`, `CAM_02_WALL_20DEG`) |
| `timestamp_sec` | `INTEGER` | Time in seconds of day (e.g., 46800 for 13:00:00) |
| `timestamp_iso` | `TEXT` | Human-readable ISO timestamp (`2026-11-29T13:14:22`) |
| `floor_x` | `REAL` | Projected floor X coordinate (0.0 to 100.0 meters) |
| `floor_y` | `REAL` | Projected floor Y coordinate (0.0 to 100.0 meters) |
| `bbox_x1, bbox_y1, bbox_x2, bbox_y2` | `REAL` | Normalized bounding box coordinates |
| `zone` | `TEXT` | Location zone (`Intersection_A`, `Corridor_North`, `Dining_Hall`) |
| `crowd_count` | `INTEGER` | Target count in detection event |
| `transit_delay_sec` | `REAL` | Measured or simulated transit delay in seconds |
| `image_path` | `TEXT` | Path to full CCTV frame capture |
| `crop_path` | `TEXT` | Path to cropped target detection image |
| `occlusion_level` | `TEXT` | Occlusion indicator (`None`, `Low`, `Medium`, `High`) |
| `is_synthetic` | `INTEGER` | Provenance flag: `1` for demo data, `0` for real CCTV detections |

### 2. `cameras` Table
Stores camera mounting metadata, optical field of view (`fov_degrees`), physical location zone, and operational status (`ONLINE`, `STANDBY`, `OFFLINE`).

### 3. `zones_config` Table
Defines geometric zone bounds (`x_min`, `x_max`, `y_min`, `y_max`) and calibrated surface areas (`calibrated_area_sqm`) for accurate crowd density calculations (e.g. `Intersection_A`: 45 m², `Corridor_North`: 60 m², `Dining_Hall`: 120 m²).

---

## 📊 Core Features & Operational Walkthrough

### 1. Ingestion Mode & DVR Controls
- **Live Stream Ingestion**: Transparently informs the operator that live hardware RTSP streaming is offline and falls back to latest stored telemetry.
- **Historical DVR Archive**: Filters detection events across time using `timestamp_sec` (e.g., 13:00 to 13:30 lunch rush).
- **Camera Switching**: Toggle between individual sensors or `ALL CAMERAS`.

### 2. Top KPI Cards
- **Current Total Footfall**: Live count of detection events in active scope.
- **Peak Bottleneck Zone**: Dynamically computes highest congestion resistance.
- **Highest Crowd Density (people/m²)**: Calculated strictly using calibrated zone geometry. Displays explicit calibration notice.
- **Maximum Transit Delay**: Reports longest recorded travel delay in seconds.

### 3. Split-Screen Visualization
- **Left: CCTV Frame Preview**: Shows surveillance frame, bounding boxes, ground footfall points, occlusion badges, and camera optical specs.
- **Right: 2D Floorplan Heatmap**: Evaluates `floor_x` and `floor_y` coordinates using `scipy.stats.gaussian_kde` over `Intersection_A`, `Corridor_North`, and `Dining_Hall`.

### 4. Grounded Natural-Language AI Query Engine
- Implemented in `3_rag_backend/query_engine.py` via `ask_campus_ai()`.
- Deterministically executes SQL queries against `data/campus_vision.db` with zero hallucinations.
- Answers benchmark questions including:
  - *"Which hallway intersection had the worst crowding during the 1:00 PM break, and what was the average transit delay?"*
  - *"Which zone experienced the highest congestion?"*
  - *"What was the peak footfall during the selected time?"*
  - *"Which camera recorded the highest crowd density?"*
  - *"Which area experienced the maximum transit delay?"*

### 5. Visual Evidence Gallery
- Horizontally displays cropped CCTV images matching query results with camera ID, timestamp, bounding box coordinates, and occlusion level.

---

## 🔌 How to Add Real CCTV Detection Data

To ingest real detections from an active computer vision pipeline (e.g., YOLOv8 + ByteTrack / DeepSORT), call the `insert_detection()` function in `utils/database.py`:

```python
from utils.database import insert_detection

# Example real detection event
real_event = {
    "camera_id": "CAM_01_DOME_70DEG",
    "timestamp_sec": 47650,  # 13:14:10
    "timestamp_iso": "2026-11-29T13:14:10",
    "floor_x": 48.2,         # Computed via cv2.findHomography / cv2.perspectiveTransform
    "floor_y": 51.7,
    "bbox_x1": 330, "bbox_y1": 260, "bbox_x2": 400, "bbox_y2": 410,
    "zone": "Intersection_A",
    "crowd_count": 1,
    "transit_delay_sec": 42.5,
    "image_path": "assets/images/cam_01_frame.jpg",
    "crop_path": "assets/images/crop_person_1.jpg",
    "occlusion_level": "Low",
    "is_synthetic": 0        # 0 = Genuine Live Camera Detection
}

new_record_id = insert_detection(real_event)
print(f"Ingested real detection #{new_record_id}")
```

---

## 🤖 Connecting an External LLM (Optional)

`3_rag_backend/query_engine.py` automatically detects whether an external API key is set in your environment:

```powershell
# To enable Gemini API augmentation:
$env:GEMINI_API_KEY = "your-api-key-here"

# Or OpenAI:
$env:OPENAI_API_KEY = "your-api-key-here"
```

If no API key is supplied, the system seamlessly operates in **Deterministic Analytical RAG Mode**, querying the SQLite database directly and answering all natural language inquiries with complete mathematical grounding and zero hallucination.

---

## ⚠️ Known Limitations & Assumptions

1. **Spatial Homography**: Coordinate mapping (`floor_x`, `floor_y`) assumes a calibrated planar perspective transformation ($3 \times 3$ homography matrix) between camera optical pixels and the campus 2D coordinate plane.
2. **KDE vs. Calibrated Density**: 2D Gaussian KDE depicts spatial probability concentration. Metric crowd density ($\text{people}/\text{m}^2$) requires the configured zone surface areas from `zones_config`.
3. **Live Camera Streams**: Live RTSP streaming requires local IP camera credentials. In their absence, the dashboard operates in DVR forensic mode and previews the latest stored frames.
>>>>>>> 1414ed56f9d3300ca7a1f8eb3b34e852ef24e7c9
