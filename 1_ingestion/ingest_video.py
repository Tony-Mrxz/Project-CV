"""
1_ingestion/ingest_video.py
----------------------------
Direct MP4 video insertion & end-to-end processing pipeline for Campus Vision AI.

Workflow:
---------
1. Validates input .mp4 video file and extracts reference preview frame.
2. Calibrates 3×3 metric homography (.npy) and zone boundaries (.json).
3. Executes tracker pipeline (LAB-CLAHE + YOLOv11n-pose + ByteTrack + metric homography).
4. Aggregates rolling 10-second zone metrics into SQLite for the operator dashboard.

Usage:
------
# 1. Insert and process any MP4 video:
python 1_ingestion/ingest_video.py --video data/videos/my_cctv.mp4 --cam_id cam_cctv01

# 2. Process with frame limits (e.g. first 200 frames):
python 1_ingestion/ingest_video.py --video path/to/footage.mp4 --cam_id cam01 --max-frames 200

# 3. Interactive calibration (click 4 floor corners with OpenCV GUI):
python 1_ingestion/ingest_video.py --video path/to/footage.mp4 --cam_id cam01 --interactive

# 4. Record the clip as 1:00 PM footage so time-based questions resolve:
python 1_ingestion/ingest_video.py --video path/to/footage.mp4 --cam_id cam01 --start-time "13:00"

Zone names: edit the "name"/"label" fields in data/zones_<cam_id>.json to human
readable ids (Hall_A, Hall_B, Main_Corridor) before ingesting so questions like
"which hall was full?" match the zones stored in the database.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Optional

import cv2

_ROOT_DIR = Path(__file__).resolve().parent.parent

_TIME_FORMAT = 'use HH:MM, HH:MM:SS (24-hour, e.g. "13:00") or a plain number of seconds'


def parse_start_time(value) -> float:
    """Turn ``"13:00"``, ``"13:00:30"`` or bare seconds into a timestamp offset.

    A clock time becomes seconds since midnight (``13:00`` -> 46800.0), which is
    what `2_cv_engine/tracker_pipeline.py --start-time` expects; a plain number is
    already an offset in seconds. Kept local because this script drives the tracker
    as a subprocess and never imports it.
    """
    if value is None or str(value).strip() == "":
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if ":" not in text:
        try:
            return float(text)
        except ValueError as exc:
            raise ValueError(f"invalid --start-time {value!r}: {_TIME_FORMAT}") from exc

    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"invalid --start-time {value!r}: {_TIME_FORMAT}")
    try:
        units = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"invalid --start-time {value!r}: {_TIME_FORMAT}") from exc
    units = units + [0.0] * (3 - len(units))
    hours, minutes, seconds = units
    if hours < 0 or minutes < 0 or seconds < 0 or minutes >= 60 or seconds >= 60:
        raise ValueError(f"invalid --start-time {value!r}: clock fields must be non-negative and < 60")
    return hours * 3600.0 + minutes * 60.0 + seconds


def _start_time_arg(value: str) -> float:
    try:
        return parse_start_time(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def validate_mp4(video_path: Path) -> tuple[bool, int, int, int]:
    """Check that video file exists and can be opened by OpenCV. Returns (ok, width, height, total_frames)."""
    if not video_path.exists():
        print(f"[ERROR] Video file not found: {video_path}")
        return False, 0, 0, 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] OpenCV could not open video: {video_path}")
        return False, 0, 0, 0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    return True, width, height, total_frames


def extract_reference_frame(video_path: Path, cam_id: str, target_frame_idx: int = 15) -> Optional[Path]:
    """Extract a representative frame from the MP4 video and save to data/frames and assets/images."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
    frame_no = min(target_frame_idx, max(0, total_frames - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return None

    frames_dir = _ROOT_DIR / "data" / "frames"
    assets_dir = _ROOT_DIR / "assets" / "images"
    frames_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    out_frame = frames_dir / f"{cam_id}_frame.jpg"
    out_asset = assets_dir / f"{cam_id}_frame.jpg"
    cv2.imwrite(str(out_frame), frame)
    cv2.imwrite(str(out_asset), frame)
    print(f"[ingest_video] Extracted reference snapshot -> {out_frame}")
    return out_frame


def run_calibration(
    video_path: Path,
    cam_id: str,
    interactive: bool = False,
    src_coords: Optional[str] = None,
    metric_coords: Optional[str] = None,
) -> bool:
    """Compute CCTV -> floorplan metric homography and default zones."""
    cmd = [
        sys.executable,
        "1_ingestion/calibrate_homography.py",
        "--video",
        str(video_path),
        "--cam_id",
        cam_id,
        "--output_dir",
        "data",
    ]
    if interactive:
        print("[ingest_video] Opening interactive 4-point OpenCV GUI...")
    else:
        cmd.append("--no-gui")
        if src_coords:
            cmd.extend(["--src_coords", src_coords])
        else:
            cmd.append("--auto")

    if metric_coords:
        cmd.extend(["--metric_coords", metric_coords])

    res = subprocess.run(cmd, cwd=str(_ROOT_DIR), check=False)
    return res.returncode == 0


def run_tracker(
    video_path: Path,
    cam_id: str,
    max_frames: Optional[int] = None,
    start_frame: int = 0,
    start_time: float = 0.0,
    model: str = "yolo11n-pose.pt",
    replace: bool = True,
) -> bool:
    """Run YOLOv11n-pose + ByteTrack tracking pipeline."""
    cmd = [
        sys.executable,
        "2_cv_engine/tracker_pipeline.py",
        "--camera-id",
        cam_id,
        "--source",
        str(video_path),
        "--data-dir",
        "data",
        "--model",
        model,
        "--start-time",
        f"{float(start_time):.3f}",
    ]
    if replace:
        cmd.append("--replace")
    if max_frames and max_frames > 0:
        cmd.extend(["--max-frames", str(max_frames)])
    if start_frame and start_frame > 0:
        cmd.extend(["--start-frame", str(start_frame)])

    print(f"\n[ingest_video] Running CV tracker pipeline for {cam_id}...")
    res = subprocess.run(cmd, cwd=str(_ROOT_DIR), check=False)
    return res.returncode == 0


def run_aggregation() -> bool:
    """Aggregate windowed zone metrics into SQLite."""
    cmd = [
        sys.executable,
        "3_rag_backend/query_engine.py",
        "--aggregate",
        "--db",
        "data/campus_vision.db",
    ]
    print("\n[ingest_video] Aggregating 10-second zone metrics...")
    res = subprocess.run(cmd, cwd=str(_ROOT_DIR), check=False)
    return res.returncode == 0


def print_database_summary(cam_id: str) -> None:
    """Query and display summary telemetry from SQLite."""
    db_path = _ROOT_DIR / "data" / "campus_vision.db"
    if not db_path.exists():
        return

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM detections WHERE camera_id = ?", (cam_id,))
    det_count = cur.fetchone()[0]

    cur.execute("SELECT COUNT(DISTINCT track_id) FROM detections WHERE camera_id = ?", (cam_id,))
    track_count = cur.fetchone()[0]

    cur.execute(
        "SELECT is_occluded, COUNT(*) FROM detections WHERE camera_id = ? GROUP BY is_occluded",
        (cam_id,),
    )
    occ_map = {row[0]: row[1] for row in cur.fetchall()}

    cur.execute(
        "SELECT zone_id, COUNT(*) FROM detections WHERE camera_id = ? GROUP BY zone_id ORDER BY COUNT(*) DESC",
        (cam_id,),
    )
    zone_counts = cur.fetchall()

    cur.execute("SELECT COUNT(*) FROM zone_metrics WHERE camera_id = ?", (cam_id,))
    metric_count = cur.fetchone()[0]
    conn.close()

    print("\n" + "=" * 60)
    print(f"PIPELINE SUMMARY: Camera Channel [{cam_id}]")
    print("=" * 60)
    print(f"Total Detections Logged     : {det_count}")
    print(f"Unique Track IDs (ByteTrack): {track_count}")
    print(f"Ground Contact Points       : {occ_map.get(0, 0)} visible ankles, {occ_map.get(1, 0)} torso-extrapolated")
    print(f"Zone Distribution           : {', '.join(f'{r[0]}: {r[1]}' for r in zone_counts) if zone_counts else 'None'}")
    print(f"Aggregated 10s Metric Windows: {metric_count}")
    print("=" * 60)
    print("\n[NEXT STEP] View telemetry in the operator console:")
    print("   streamlit run 4_dashboard/app.py\n")


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Insert an MP4 CCTV video and run calibration, tracking, and metric aggregation."
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to local .mp4 video file (e.g. data/videos/cam01.mp4)",
    )
    parser.add_argument(
        "--cam_id",
        default=None,
        help="Camera channel identifier (defaults to video filename stem, e.g. cam01)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum video frames to process (optional; processes entire video if omitted)",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Start tracking from frame N (skips initial frames if needed)",
    )
    parser.add_argument(
        "--start-time",
        type=_start_time_arg,
        default=0.0,
        help=(
            "Real-world time of the first frame, e.g. \"13:00\" / \"13:00:30\" (24-hour) or 46800 (seconds). "
            "Offsets every timestamp_sec so questions like \"at 1:00 PM, which hall was full?\" resolve "
            "(default: 0.0 = video-relative seconds)"
        ),
    )
    parser.add_argument(
        "--model",
        default="yolo11n-pose.pt",
        help="Ultralytics pose model weights (default: yolo11n-pose.pt)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive OpenCV GUI to manually click 4 floor corners",
    )
    parser.add_argument(
        "--src-coords",
        default=None,
        help='4 camera floor points in pixels: "x0,y0 x1,y1 x2,y2 x3,y3"',
    )
    parser.add_argument(
        "--metric-coords",
        default=None,
        help='4 metric floor coordinates in metres: "x0,y0 x1,y1 x2,y2 x3,y3"',
    )
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Only calibrate homography without running detection/tracking",
    )
    return parser


def main() -> None:
    args = parse_args().parse_args()

    video_path = Path(args.video).resolve()
    cam_id = args.cam_id or video_path.stem

    print(f"\n[ingest_video] Selected MP4 video: {video_path}")
    print(f"[ingest_video] Camera channel ID: {cam_id}")
    if args.start_time:
        hh = int(args.start_time // 3600) % 24
        mm = int((args.start_time % 3600) // 60)
        print(f"[ingest_video] Frame 0 timestamped as {hh:02d}:{mm:02d} ({args.start_time:.1f}s since midnight)")

    # 1. Validate MP4 video
    ok, width, height, total_frames = validate_mp4(video_path)
    if not ok:
        sys.exit(1)
    print(f"[ingest_video] Video validated: {width}x{height} | {total_frames} total frames")

    # 2. Extract reference frame
    extract_reference_frame(video_path, cam_id, target_frame_idx=args.start_frame or 15)

    # 3. Homography Calibration
    print(f"\n[ingest_video] Calibrating metric homography for {cam_id}...")
    cal_ok = run_calibration(
        video_path=video_path,
        cam_id=cam_id,
        interactive=args.interactive,
        src_coords=args.src_coords,
        metric_coords=args.metric_coords,
    )
    if not cal_ok:
        sys.exit("[ERROR] Homography calibration failed.")

    if args.calibrate_only:
        print("[ingest_video] Calibration complete (--calibrate-only specified).")
        return

    # 4. Run Tracker Pipeline
    track_ok = run_tracker(
        video_path=video_path,
        cam_id=cam_id,
        max_frames=args.max_frames,
        start_frame=args.start_frame,
        start_time=args.start_time,
        model=args.model,
    )
    if not track_ok:
        sys.exit("[ERROR] Tracker pipeline failed.")

    # 5. Run Aggregation
    run_aggregation()

    # 6. Database Summary
    print_database_summary(cam_id)


if __name__ == "__main__":
    main()
