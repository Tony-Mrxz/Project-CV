"""Low-FPS pedestrian tracking pipeline for campus cameras.

For every frame of a camera source this module

1. tracks person detections (COCO class 0) with YOLO11n-pose + ByteTrack,
2. estimates the ground-plane foot point in pixels, handling legs that are
   occluded by desks, turnstiles, belts, etc.,
3. projects that pixel into real floor coordinates (metres) with a homography,
4. derives a short-window walking speed and the zone the person is standing in,
5. saves a crop per tracked person and appends one SQLite row per detection.

Data files (all relative to ``--data-dir``, default ``data/``)
-------------------------------------------------------------
``homography_<cam_id>.json``
    3x3 matrix ``H`` mapping *pixel* -> *floor metres*, either as a bare
    nested list or as ``{"H": [[...], [...], [...]]}``. ``.npy`` is also
    accepted. Build it from >=4 clicked pixel/floor pairs::

        pts_px  = np.float32([[640, 1080], [1280, 1080], [300, 400], [1600, 400]])
        pts_flr = np.float32([[2.1, 0.0], [6.8, 0.0], [-1.0, 9.4], [12.0, 9.4]])
        H, _ = cv2.findHomography(pts_px, pts_flr)
        json.dump(H.tolist(), open("data/homography_cam01.json", "w"))

``zones_<cam_id>.json``
    Floor-plane polygons in metres.  A zone may be named with ``name``,
    ``label``, ``zone_id`` or ``id``; the first one present wins, so plain
    human-readable names that an operator can ask about in natural language
    (``Hall_A``, ``Main_Corridor``) are preferred over generated ids::

        {"zones": [{"name": "Hall_A", "polygon": [[0, 0], [5, 0], [5, 8], [0, 8]]}]}

``crops/``
    Output directory for ``<cam_id>_<track_id>_<frame_idx>.jpg`` images.

``campus_vision.db``
    SQLite database holding the ``detections`` table (see ``TABLE_DDL``).

Usage
-----
    python 2_cv_engine/tracker_pipeline.py --camera-id cam01 --source videos/cam01.mp4
    python 2_cv_engine/tracker_pipeline.py --camera-id cam01 --source 0 --width 1280 --height 720
    # Record the clip as starting at 1:00 PM so timestamps are wall-clock seconds
    python 2_cv_engine/tracker_pipeline.py --camera-id cam01 --source cam01.mp4 --start-time 13:00
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sqlite3
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable, Optional

import cv2
import numpy as np
from ultralytics import YOLO

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

enhance_frame = importlib.import_module("1_ingestion.preprocess").enhance_frame

# --- COCO-17 keypoint indices -------------------------------------------------
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_ANKLE, RIGHT_ANKLE = 15, 16

MIN_KPT_CONF = 0.45
# (hip_y - shoulder_y) is the torso length in pixels; a person's legs are
# roughly 1.15 torsos long, which is what we extrapolate below the hips.
LEG_PER_TORSO = 1.15

PERSON_CLASS_ID = 0
_CUSTOM_TRACKER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bytetrack_cctv.yaml")
TRACKER_CONFIG = _CUSTOM_TRACKER_PATH if os.path.isfile(_CUSTOM_TRACKER_PATH) else "bytetrack.yaml"

TABLE_DDL = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY,
    camera_id TEXT,
    timestamp_sec REAL,
    track_id INTEGER,
    floor_x REAL,
    floor_y REAL,
    speed_mps REAL,
    zone_id TEXT,
    is_occluded INTEGER,
    bbox_json TEXT,
    crop_path TEXT
)
"""

TABLE_INDEX = "CREATE INDEX IF NOT EXISTS idx_detections_cam_ts ON detections (camera_id, timestamp_sec)"


# --- geometry ----------------------------------------------------------------
def load_homography(path: str) -> np.ndarray:
    """Read a 3x3 pixel -> floor-metre homography from ``path``."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"homography file not found: {path}. Create it with cv2.findHomography "
            "from at least 4 pixel/floor-metre point pairs."
        )
    if path.lower().endswith(".npy"):
        matrix = np.load(path)
    else:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        matrix = np.asarray(payload.get("H", payload) if isinstance(payload, dict) else payload, dtype=np.float64)

    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or abs(float(np.linalg.det(matrix))) < 1e-12:
        raise ValueError(f"{path} must contain a non-degenerate 3x3 homography, got shape {matrix.shape}")
    return matrix


def zone_name_from(entry: dict, fallback: str) -> str:
    """Pick the human-readable name a zone should be stored under.

    ``calibrate_homography.py`` emits a generated ``zone_id`` (``cam_01_zone_A``)
    plus a readable ``label``; the label is what an operator types into a
    question, so it wins. Must stay in sync with
    ``3_rag_backend.query_engine._load_calibrated_zone_areas``, which looks up
    zone areas by the same string.
    """
    for key in ("name", "label", "zone_id", "id"):
        value = entry.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return fallback


def load_zones(path: str) -> list[tuple[str, np.ndarray]]:
    """Read ``(zone_id, polygon)`` pairs in floor metres from ``path``."""
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    raw = payload.get("zones", payload) if isinstance(payload, dict) else payload
    zones: list[tuple[str, np.ndarray]] = []
    for index, entry in enumerate(raw):
        if isinstance(entry, dict):
            zone_id = zone_name_from(entry, fallback=str(index))
            points = entry.get("polygon", entry.get("polygon_meters", entry.get("points")))
        else:
            zone_id, points = str(index), entry
        polygon = np.asarray(points, dtype=np.float32)
        if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] < 2:
            raise ValueError(f"{path}: zone {zone_id!r} needs >=3 (x, y) points")
        zones.append((zone_id, polygon.reshape(-1, 1, 2)))
    return zones


def pixel_to_floor(matrix: np.ndarray, x: float, y: float) -> Optional[tuple[float, float]]:
    """Project one pixel onto the floor plane; ``None`` if it lands at infinity."""
    transformed = cv2.perspectiveTransform(np.float64([[[float(x), float(y)]]]), matrix)[0][0]
    if not np.isfinite(transformed).all():
        return None
    return float(transformed[0]), float(transformed[1])


def assign_zone(zones: Iterable[tuple[str, np.ndarray]], floor_x: float, floor_y: float) -> Optional[str]:
    """Return the id of the first zone containing the floor point, else ``None``."""
    point = (float(floor_x), float(floor_y))
    for zone_id, polygon in zones:
        # >= 0 means inside or exactly on the boundary.
        if cv2.pointPolygonTest(polygon, point, False) >= 0:
            return zone_id
    return None


# --- foot-point estimation ---------------------------------------------------
def _mean_visible(keypoints: np.ndarray, indices: Iterable[int], threshold: float) -> Optional[np.ndarray]:
    visible = [keypoints[i] for i in indices if keypoints[i, 2] > threshold]
    if not visible:
        return None
    return np.mean(np.asarray(visible, dtype=np.float32)[:, :2], axis=0)


def estimate_foot_point(
    keypoints: Optional[np.ndarray],
    bbox: np.ndarray,
    frame_shape: tuple[int, int],
    threshold: float = MIN_KPT_CONF,
) -> tuple[float, float, int]:
    """Guess where a person touches the ground, working around occluded legs.

    Returns ``(foot_x, foot_y, is_occluded)`` in pixels, clamped to the frame so
    the extrapolated point stays usable for the homography and for cropping.
    """
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    fallback_x = min(max((x1 + x2) * 0.5, 0.0), width - 1.0)
    fallback_y = min(max(y2, 0.0), height - 1.0)

    if keypoints is None or keypoints.shape[0] < 17:
        return fallback_x, fallback_y, 1

    # Best case: both ankles are seen, so their midpoint is the ground contact.
    if keypoints[LEFT_ANKLE, 2] > threshold and keypoints[RIGHT_ANKLE, 2] > threshold:
        ankles = keypoints[[LEFT_ANKLE, RIGHT_ANKLE], :2].mean(axis=0)
        return float(ankles[0]), float(ankles[1]), 0

    # Legs hidden (desk / turnstile): scale a visible torso up by LEG_PER_TORSO
    # and hang it below the hips to synthesise a ground contact point.
    hips = _mean_visible(keypoints, (LEFT_HIP, RIGHT_HIP), threshold)
    shoulders = _mean_visible(keypoints, (LEFT_SHOULDER, RIGHT_SHOULDER), threshold)
    if hips is not None and shoulders is not None:
        torso = float(hips[1] - shoulders[1])
        if torso > 0.0:
            foot_x = min(max(float(hips[0]), 0.0), width - 1.0)
            foot_y = min(max(float(hips[1]) + LEG_PER_TORSO * torso, 0.0), height - 1.0)
            return foot_x, foot_y, 1

    # Neither torso nor feet recoverable - the bbox bottom is all we have.
    return fallback_x, fallback_y, 1


def is_valid_human_detection(
    bbox: np.ndarray,
    det_conf: float,
    keypoints: Optional[np.ndarray],
    frame_shape: tuple[int, int],
) -> bool:
    """
    Validate a YOLO class-0 detection using COCO-17 pose keypoints and geometry.

    Rejects non-human objects (e.g., umbrellas, bags, bollards) that lack
    anatomical keypoints, while retaining occluded, distant, and lying humans.
    """
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    if bw < 14.0 or bh < 16.0:
        return False
    if (bw * bh) > 0.85 * float(width * height):
        return False

    if keypoints is None or keypoints.shape[0] < 17:
        return det_conf >= 0.78

    vis_25 = keypoints[keypoints[:, 2] >= 0.25]
    vis_40 = keypoints[keypoints[:, 2] >= 0.40]
    n_25 = int(len(vis_25))
    n_40 = int(len(vis_40))

    # Reject objects like umbrellas/props unless they have clear human keypoints
    if det_conf < 0.78:
        if n_25 < 3:
            return False
        span_x = float(vis_25[:, 0].max() - vis_25[:, 0].min())
        span_y = float(vis_25[:, 1].max() - vis_25[:, 1].min())
        if max(span_x, span_y) < 0.12 * max(bw, bh):
            return False

    # Borderline low-confidence detections (e.g. 0.18-0.32) need core body joints
    # (head/shoulders/hips) so occluded & lying humans pass while clutter drops.
    if det_conf < 0.32:
        core_indices = (0, 1, 2, 3, 4, 5, 6, 11, 12)
        core_vis = sum(1 for idx in core_indices if keypoints[idx, 2] >= 0.25)
        if n_25 < 4 or n_40 < 2 or core_vis < 2:
            return False

    return True


def keypoints_to_xy_conf(result, index: int) -> Optional[np.ndarray]:
    """Return a ``(17, 3)`` float32 array of ``(x, y, conf)`` for detection ``index``."""
    keypoints = getattr(result, "keypoints", None)
    if keypoints is None or getattr(keypoints, "data", None) is None or index >= keypoints.data.shape[0]:
        return None

    def _numpy(value):
        return np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value, dtype=np.float32)

    data = _numpy(keypoints.data[index])
    if data.ndim != 2 or data.shape[0] < 17:
        return None
    if data.shape[1] < 3 and getattr(keypoints, "conf", None) is not None:
        data = np.concatenate([data, _numpy(keypoints.conf)[index].reshape(-1, 1)], axis=1)
    return data[:17]


# --- per-track state ---------------------------------------------------------
@dataclass
class TrackMemory:
    """Recent floor positions for one track id, used for a smoothed speed."""

    window: int = 3
    min_dt: float = 0.10
    max_gap: float = 5.0
    samples: Deque[tuple[float, float, float]] = field(default_factory=deque)
    speed: Optional[float] = None

    def update(self, timestamp_sec: float, floor_x: float, floor_y: float) -> Optional[float]:
        """Add a sample and return the mean speed over the retained window.

        Straight-line displacement (not path length) keeps a jittery foot point
        from inflating the reading; ``None`` means "not enough history yet".
        """
        if self.samples:
            dt = timestamp_sec - self.samples[-1][0]
            if dt <= 0.0:
                return self.speed
            if dt > self.max_gap:
                # The track vanished and (likely) came back: nothing before here
                # is evidence about how fast this person is walking now.
                self.samples.clear()
                self.speed = None
        self.samples.append((timestamp_sec, floor_x, floor_y))
        while len(self.samples) > self.window:
            self.samples.popleft()

        first, last = self.samples[0], self.samples[-1]
        elapsed = last[0] - first[0]
        if elapsed < self.min_dt:
            return self.speed
        self.speed = float(np.hypot(last[1] - first[1], last[2] - first[2]) / elapsed)
        return self.speed


# --- persistence -------------------------------------------------------------
class DetectionWriter:
    """Streams detection rows into the ``detections`` table."""

    def __init__(self, db_path: str, camera_id: str, commit_every: int = 25):
        os.makedirs(os.path.dirname(os.path.abspath(db_path)) or ".", exist_ok=True)
        self.camera_id = camera_id
        self.commit_every = commit_every
        self.connection = sqlite3.connect(db_path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute(TABLE_DDL)
        self.connection.execute(TABLE_INDEX)
        self.connection.commit()
        self._pending = 0

    def add(self, record: dict) -> None:
        self.connection.execute(
            """
            INSERT INTO detections
                (camera_id, timestamp_sec, track_id, floor_x, floor_y,
                 speed_mps, zone_id, is_occluded, bbox_json, crop_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.camera_id,
                record["timestamp_sec"],
                record["track_id"],
                record["floor_x"],
                record["floor_y"],
                record["speed_mps"],
                record["zone_id"],
                int(record["is_occluded"]),
                record["bbox_json"],
                record["crop_path"],
            ),
        )
        self._pending += 1
        if self._pending >= self.commit_every:
            self.flush()

    def clear_camera(self, camera_id: Optional[str] = None) -> None:
        """Delete previous detection rows for ``camera_id`` before re-ingesting."""
        target = camera_id or self.camera_id
        self.connection.execute("DELETE FROM detections WHERE camera_id = ?", (target,))
        self.connection.commit()

    def flush(self) -> None:
        self.connection.commit()
        self._pending = 0

    def close(self) -> None:
        self.flush()
        self.connection.close()


# --- pipeline ----------------------------------------------------------------
class TrackerPipeline:
    def __init__(
        self,
        camera_id: str,
        homography: np.ndarray,
        zones: list[tuple[str, np.ndarray]],
        writer: DetectionWriter,
        model_path: str = "yolo11n-pose.pt",
        crops_dir: str = os.path.join("data", "crops"),
        conf: float = 0.18,
        imgsz: int = 960,
        device: Optional[str] = None,
        tracker: str = TRACKER_CONFIG,
    ):
        self.camera_id = camera_id
        self.homography = homography
        self.zones = zones
        self.writer = writer
        self.crops_dir = crops_dir
        self.tracks: dict[int, TrackMemory] = {}
        self.last_seen: dict[int, float] = {}
        os.makedirs(crops_dir, exist_ok=True)

        self.model = YOLO(model_path)

        track_kwargs = {
            "tracker": tracker,
            "persist": True,
            "classes": [PERSON_CLASS_ID],
            "conf": conf,
            "iou": 0.50,
            "imgsz": imgsz,
            "verbose": False,
        }
        if device:
            track_kwargs["device"] = device
        self.track_kwargs = track_kwargs

    def process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        timestamp_sec: float,
        *,
        enhanced: bool = False,
    ) -> list[dict]:
        """Enhance, track, project, zone-tag and persist every person visible in ``frame``."""
        enhanced_frame = frame if enhanced else enhance_frame(frame)
        results = self.model.track(enhanced_frame, **self.track_kwargs)
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or boxes.id is None or len(boxes) == 0:
            self._prune_tracks(timestamp_sec)
            return []

        height, width = enhanced_frame.shape[:2]
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()

        records: list[dict] = []
        for index, track_id in enumerate(ids):
            bbox = xyxy[index]
            det_conf = float(confs[index])
            keypoints = keypoints_to_xy_conf(result, index)
            if not is_valid_human_detection(bbox, det_conf, keypoints, (height, width)):
                continue
            foot_x, foot_y, is_occluded = estimate_foot_point(keypoints, bbox, frame_shape=(height, width))

            floor_point = pixel_to_floor(self.homography, foot_x, foot_y)
            if floor_point is None:
                continue
            floor_x, floor_y = floor_point

            memory = self.tracks.setdefault(int(track_id), TrackMemory())
            speed = memory.update(timestamp_sec, floor_x, floor_y)
            self.last_seen[int(track_id)] = timestamp_sec

            crop_path = self._save_crop(enhanced_frame, bbox, frame_idx, int(track_id))
            records.append(
                {
                    "timestamp_sec": timestamp_sec,
                    "track_id": int(track_id),
                    "floor_x": floor_x,
                    "floor_y": floor_y,
                    "speed_mps": None if speed is None else round(float(speed), 4),
                    "zone_id": assign_zone(self.zones, floor_x, floor_y),
                    "is_occluded": is_occluded,
                    "bbox_json": json.dumps(
                        {
                            "x1": round(float(bbox[0]), 2),
                            "y1": round(float(bbox[1]), 2),
                            "x2": round(float(bbox[2]), 2),
                            "y2": round(float(bbox[3]), 2),
                            "conf": round(float(confs[index]), 4),
                        }
                    ),
                    "crop_path": crop_path,
                }
            )

        for record in records:
            self.writer.add(record)
        self._prune_tracks(timestamp_sec)
        return records

    def _save_crop(self, frame: np.ndarray, bbox: np.ndarray, frame_idx: int, track_id: int) -> str:
        height, width = frame.shape[:2]
        x1 = int(np.clip(np.floor(bbox[0]), 0, width - 1))
        y1 = int(np.clip(np.floor(bbox[1]), 0, height - 1))
        x2 = int(np.clip(np.ceil(bbox[2]), x1 + 1, width))
        y2 = int(np.clip(np.ceil(bbox[3]), y1 + 1, height))
        path = os.path.join(self.crops_dir, f"{self.camera_id}_{track_id}_{frame_idx}.jpg").replace("\\", "/")
        cv2.imwrite(path, frame[y1:y2, x1:x2])
        return path

    def _prune_tracks(self, timestamp_sec: float, max_age: float = 60.0) -> None:
        """Drop history for ids ByteTrack has not refreshed in a while.

        ByteTrack reuses ids after a track dies, so stale motion history would
        otherwise produce a wrong speed for a different person.
        """
        for track_id, seen in list(self.last_seen.items()):
            if timestamp_sec - seen > max_age:
                self.last_seen.pop(track_id, None)
                self.tracks.pop(track_id, None)

    def _annotate_frame(self, frame: np.ndarray, det_records: list[dict]) -> np.ndarray:
        """Draw detection boxes, track IDs, occlusion state, and zones on ``frame``."""
        ann_frame = frame.copy()
        for rec in det_records:
            b = json.loads(rec["bbox_json"])
            is_occ = int(rec.get("is_occluded") or 0)
            color = (0, 165, 255) if is_occ else (0, 230, 118)
            conf_val = b.get("conf")
            conf_str = f" {conf_val:.2f}" if conf_val is not None else ""
            occ_str = " [OCCL]" if is_occ else ""
            label = f"ID:{rec['track_id']}{conf_str}{occ_str} {rec.get('zone_id') or ''}".strip()
            cv2.rectangle(ann_frame, (int(b["x1"]), int(b["y1"])), (int(b["x2"]), int(b["y2"])), color, 2)
            cv2.putText(
                ann_frame,
                label,
                (int(b["x1"]), max(20, int(b["y1"]) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )
        return ann_frame

    def run(
        self,
        source,
        fps: Optional[float] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        max_frames: Optional[int] = None,
        start_frame: int = 0,
        start_time_sec: float = 0.0,
    ) -> int:
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise RuntimeError(f"cannot open video source: {source!r}")
        if width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if start_frame > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        live = isinstance(source, int) or str(source).startswith(("rtsp://", "rtmp://", "http://", "https://"))
        stream_fps = capture.get(cv2.CAP_PROP_FPS)
        if fps is None:
            fps = stream_fps if stream_fps > 1.0 else 25.0
        started_wall = time.time()

        frame_idx = max(0, start_frame) - 1
        processed = 0
        total = 0
        frames_dir = os.path.join(self.crops_dir, "..", "frames")
        cam_frames_dir = os.path.join(frames_dir, self.camera_id)
        os.makedirs(cam_frames_dir, exist_ok=True)
        if not live:
            for existing in os.listdir(cam_frames_dir):
                if existing.endswith(".jpg"):
                    try:
                        os.remove(os.path.join(cam_frames_dir, existing))
                    except OSError:
                        pass
        frame_saved = False

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_idx += 1
                if max_frames is not None and max_frames > 0 and processed >= max_frames:
                    break
                processed += 1
                stamp = time.time() if live else round(start_time_sec + frame_idx / fps, 3)
                proc_frame = enhance_frame(frame)
                det_records = self.process_frame(proc_frame, frame_idx, stamp, enhanced=True)
                total += len(det_records)

                ann_frame = self._annotate_frame(proc_frame, det_records)
                split_frame_path = os.path.join(cam_frames_dir, f"frame_{frame_idx:06d}_t{stamp:.3f}.jpg")
                cv2.imwrite(split_frame_path, ann_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])

                # Keep a summary snapshot as well for calibration/compatibility
                if not frame_saved and (len(det_records) > 0 or frame_idx >= 30):
                    cv2.imwrite(os.path.join(frames_dir, f"{self.camera_id}_frame.jpg"), ann_frame)
                    frame_saved = True
        finally:
            capture.release()
            self.writer.flush()
            print(f"[{self.camera_id}] {processed} frames -> {total} detection rows")
        return total


def parse_source(source: str):
    return int(source) if source.isdigit() else source


def parse_start_time(value) -> float:
    """Turn ``"13:00"``, ``"13:00:30"`` or a bare seconds value into a float offset.

    A clock time becomes seconds since midnight (``13:00`` -> 46800.0) so the
    indexed rows carry wall-clock time and natural-language queries such as
    "at 1:00 PM" resolve; a plain number is taken as an offset in seconds.
    """
    if value is None or value == "":
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if ":" not in text:
        try:
            return float(text)
        except ValueError as exc:
            raise ValueError(f"invalid --start-time {value!r}: use HH:MM, HH:MM:SS, or seconds") from exc

    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"invalid --start-time {value!r}: use HH:MM, HH:MM:SS, or seconds")
    try:
        units = [float(part) for part in parts]
    except ValueError as exc:
        raise ValueError(f"invalid --start-time {value!r}: use HH:MM, HH:MM:SS, or seconds") from exc
    units = units + [0.0] * (3 - len(units))
    hours, minutes, seconds = units
    if hours < 0 or minutes < 0 or seconds < 0 or minutes >= 60 or seconds >= 60:
        raise ValueError(f"invalid --start-time {value!r}: clock fields must be non-negative and < 60")
    return hours * 3600.0 + minutes * 60.0 + seconds


def _start_time_arg(value: str) -> float:
    """argparse wrapper so a malformed time becomes a CLI error, not a traceback."""
    try:
        return parse_start_time(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track pedestrians and log floor positions to SQLite.")
    parser.add_argument("--source", required=True, help="video file, camera index, or stream URL")
    parser.add_argument("--camera-id", required=True, help="camera id; selects homography/zones files and DB rows")
    parser.add_argument("--data-dir", default="data", help="directory holding data/ and data/crops/")
    parser.add_argument("--model", default="yolo11n-pose.pt", help="ultralytics pose weights")
    parser.add_argument("--tracker", default=TRACKER_CONFIG, help="ByteTrack config name or path")
    parser.add_argument("--conf", type=float, default=0.18, help="detection confidence threshold (paired with pose keypoint filter)")
    parser.add_argument("--imgsz", type=int, default=960, help="YOLO inference image size (higher improves distant/lying human recall)")
    parser.add_argument("--device", default=None, help='ultralytics device, e.g. "0" or "cpu"')
    parser.add_argument("--fps", type=float, default=None, help="override frame rate used for timestamps")
    parser.add_argument("--width", type=int, default=None, help="force capture width (live cameras)")
    parser.add_argument("--height", type=int, default=None, help="force capture height (live cameras)")
    parser.add_argument("--max-frames", type=int, default=None, help="stop tracking after processing N frames (0 or omitted = full video)")
    parser.add_argument("--start-frame", type=int, default=0, help="start tracking from frame N (skips intro screens)")
    parser.add_argument(
        "--start-time",
        type=_start_time_arg,
        default=0.0,
        help='wall-clock time or offset of the first frame, e.g. "13:00", "13:00:30" or 46800 (seconds) '
        "(default: 0 = video-relative timestamps)",
    )
    parser.add_argument("--replace", action="store_true", help="clear prior detections and crops for this camera-id before tracking")
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)

    npy_homography = os.path.join(args.data_dir, f"homography_{args.camera_id}.npy")
    json_homography = os.path.join(args.data_dir, f"homography_{args.camera_id}.json")
    homography_path = npy_homography if os.path.isfile(npy_homography) else json_homography
    homography = load_homography(homography_path)
    zones = load_zones(os.path.join(args.data_dir, f"zones_{args.camera_id}.json"))
    print(
        f"[{args.camera_id}] start-time offset {args.start_time:.1f}s | zones: "
        f"{', '.join(zone_id for zone_id, _ in zones) or 'none defined'}"
    )
    crops_dir = os.path.join(args.data_dir, "crops")
    writer = DetectionWriter(os.path.join(args.data_dir, "campus_vision.db"), args.camera_id)
    if args.replace:
        writer.clear_camera(args.camera_id)
        if os.path.isdir(crops_dir):
            prefix = f"{args.camera_id}_"
            for fname in os.listdir(crops_dir):
                if fname.startswith(prefix) and fname.endswith(".jpg"):
                    try:
                        os.remove(os.path.join(crops_dir, fname))
                    except OSError:
                        pass

    source = parse_source(args.source)
    pipeline = TrackerPipeline(
        camera_id=args.camera_id,
        homography=homography,
        zones=zones,
        writer=writer,
        model_path=args.model,
        crops_dir=crops_dir,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        tracker=args.tracker,
    )

    try:
        pipeline.run(
            source,
            fps=args.fps,
            width=args.width,
            height=args.height,
            max_frames=args.max_frames,
            start_frame=args.start_frame,
            start_time_sec=args.start_time,
        )
    finally:
        pipeline.writer.close()


if __name__ == "__main__":
    main()
