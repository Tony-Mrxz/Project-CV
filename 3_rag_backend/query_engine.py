#!/usr/bin/env python3
"""
3_rag_backend/query_engine.py
-----------------------------
Schema-A RAG query engine for Campus Vision AI.

• aggregate_metrics(db_path)  – groups `detections` into 10-s windows and
  writes / updates `zone_metrics`.
• ask_campus_ai(...)          – two-step local Ollama (`qwen2.5:7b`) pipeline:
      1. Schema-aware read-only SQL generation (`SELECT` only)
      2. Deterministic 0-row fallback or grounded row summarisation with
         verified `[camera_id, timestamp_sec, zone_id, bbox_json, crop_path]` evidence.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sqlite3
from typing import Any, Optional, Tuple

import requests

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(_HERE, "..", "data", "campus_vision.db")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
# Zone physical parameters (mirrors shared_db.ZONE_CONFIG & calibrated cam_01 zones)
ZONE_CONFIG = {
    "Intersection_A": {"area_m2": 120.0, "length_m": 15.0},
    "Corridor_North": {"area_m2":  60.0, "length_m": 25.0},
    "Dining_Hall":    {"area_m2": 200.0, "length_m": 20.0},
    "cam_01_zone_A":  {"area_m2":  40.0, "length_m":  8.0},
    "cam_01_zone_B":  {"area_m2":  40.0, "length_m":  8.0},
}
DEFAULT_AREA = 100.0
DEFAULT_LENGTH = 15.0


def _zone_name(entry: dict, fallback: str) -> str:
    """Resolve a zone's stored name from a `zones_*.json` entry.

    Must match `2_cv_engine/tracker_pipeline.zone_name_from`, which writes the
    same string into `detections.zone_id`; a mismatch here silently falls back to
    DEFAULT_AREA and corrupts density_ppm2 rankings.
    """
    for key in ("name", "label", "zone_id", "id"):
        value = entry.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return fallback


def _load_calibrated_zone_areas() -> dict[str, float]:
    """Read polygon areas (m^2) from `data/zones_*.json` via shoelace formula."""
    areas: dict[str, float] = {}
    data_dir = os.path.join(_HERE, "..", "data")
    for path in glob.glob(os.path.join(data_dir, "zones_*.json")):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception:
            continue
        raw_zones = payload.get("zones", payload) if isinstance(payload, dict) else payload
        if not isinstance(raw_zones, list):
            continue
        for index, entry in enumerate(raw_zones):
            if not isinstance(entry, dict):
                continue
            zid = _zone_name(entry, fallback=str(index))
            pts = entry.get("polygon", entry.get("polygon_meters", entry.get("points")))
            if not zid or not pts or len(pts) < 3:
                continue
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            n = len(pts)
            area = 0.5 * abs(sum(xs[i] * ys[(i + 1) % n] - xs[(i + 1) % n] * ys[i] for i in range(n)))
            if area > 0:
                areas[str(zid)] = round(area, 2)
    return areas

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

# ---------------------------------------------------------------------------
# SQLite schema text (fed verbatim to the LLM)
# ---------------------------------------------------------------------------
SCHEMA_TEXT = """\
TABLE detections (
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

TABLE zone_metrics (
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

_DISALLOWED_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    re.IGNORECASE,
)


def _normalize_crop_path(path: Any) -> Optional[str]:
    if not path or not isinstance(path, str):
        return None
    return path.replace("\\", "/")


def _clock(seconds: Any) -> str:
    """Render a `timestamp_sec` value as HH:MM:SS for prompt text."""
    try:
        total = int(round(float(seconds)))
    except (TypeError, ValueError):
        return str(seconds)
    sign = "-" if total < 0 else ""
    total = abs(total)
    return f"{sign}{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def _fetch_time_bounds(db_path: str) -> Optional[Tuple[float, float]]:
    """Return (min window_start_sec, max window_end_sec) currently indexed."""
    try:
        conn = sqlite3.connect(db_path)
    except sqlite3.Error:
        return None
    try:
        row = conn.execute(
            "SELECT MIN(window_start_sec), MAX(window_end_sec) FROM zone_metrics"
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    if not row or row[0] is None or row[1] is None:
        return None
    return float(row[0]), float(row[1])


# ===================================================================
# 1.  aggregate_metrics
# ===================================================================
def aggregate_metrics(db_path: str = DEFAULT_DB) -> int:
    """
    Read every row in `detections`, bucket by (zone_id, 10-s window),
    compute density and delay, then INSERT into `zone_metrics`.

    Returns the number of metric rows written.
    """
    db_path = db_path or DEFAULT_DB
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(CREATE_ZONE_METRICS_DDL)

    # Check detections table exists
    has_det = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='detections'"
    ).fetchone()
    if not has_det:
        conn.close()
        return 0

    rows = conn.execute(
        """SELECT camera_id, timestamp_sec, track_id, speed_mps, zone_id, crop_path
           FROM detections ORDER BY zone_id, timestamp_sec"""
    ).fetchall()

    # Bucket: (camera_id, zone_id, window_start) -> list[row]
    buckets: dict[tuple[str, str, int], list] = {}
    for r in rows:
        cam_key = r["camera_id"] if r["camera_id"] else "cam_01"
        zone_key = r["zone_id"] if r["zone_id"] else "Unassigned"
        ws = int((r["timestamp_sec"] or 0.0) // 10) * 10
        buckets.setdefault((cam_key, zone_key, ws), []).append(r)

    # Clear old computed metrics so we don't duplicate
    conn.execute("DELETE FROM zone_metrics")

    calibrated_areas = _load_calibrated_zone_areas()

    inserted = 0
    for (cam_id, zone_id, w_start), items in sorted(buckets.items()):
        cfg = ZONE_CONFIG.get(zone_id, {})
        area = calibrated_areas.get(zone_id, cfg.get("area_m2", DEFAULT_AREA))
        length = cfg.get("length_m", DEFAULT_LENGTH)

        unique_tracks = {r["track_id"] for r in items if r["track_id"] is not None}
        headcount = len(unique_tracks) if unique_tracks else len(items)
        density = round(headcount / area, 6)

        valid_speeds = [r["speed_mps"] for r in items if r["speed_mps"] is not None]
        if valid_speeds:
            avg_speed = round(sum(valid_speeds) / len(valid_speeds), 3)
            avg_delay = round(
                max(0.0, (length / max(avg_speed, 0.2)) - (length / 1.3)), 2
            )
        else:
            avg_speed = 0.0
            avg_delay = 0.0

        conn.execute(
            """INSERT INTO zone_metrics
               (camera_id, window_start_sec, window_end_sec, zone_id,
                zone_area_m2, headcount, density_ppm2, avg_speed_mps,
                avg_delay_sec, sample_crop_path)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                cam_id,
                float(w_start),
                float(w_start + 10),
                zone_id,
                area,
                headcount,
                density,
                avg_speed,
                avg_delay,
                _normalize_crop_path(items[0]["crop_path"]),
            ),
        )
        inserted += 1

    conn.commit()
    conn.close()
    return inserted


# ===================================================================
# 2.  Ollama helper
# ===================================================================
def _ollama_generate(prompt: str, temperature: float = 0.1) -> str:
    """Call the local Ollama generate endpoint and return the full response."""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def _apply_scope_temp_views(
    conn: sqlite3.Connection,
    camera_filter: Optional[str],
    time_range: Optional[Tuple[float, float]],
) -> None:
    """
    Create connection-local TEMP VIEWs shadowing `main.detections` and
    `main.zone_metrics` so any SELECT generated by Ollama is strictly locked
    to the active camera and time window.
    """
    det_clauses = ["1=1"]
    zm_clauses = ["1=1"]

    if camera_filter and camera_filter != "ALL":
        safe_cam = str(camera_filter).replace("'", "''")
        det_clauses.append(f"camera_id = '{safe_cam}'")
        zm_clauses.append(f"camera_id = '{safe_cam}'")

    if time_range and len(time_range) == 2:
        t_min = float(time_range[0]) - 0.005
        t_max = float(time_range[1]) + 0.005
        if float(time_range[1]) > 0.0 or float(time_range[0]) > 0.0:
            det_clauses.append(f"timestamp_sec >= {t_min} AND timestamp_sec <= {t_max}")
            zm_clauses.append(f"window_end_sec >= {t_min} AND window_start_sec <= {t_max}")

    conn.execute("DROP VIEW IF EXISTS temp.detections")
    conn.execute("DROP VIEW IF EXISTS temp.zone_metrics")
    conn.execute(
        f"CREATE TEMP VIEW detections AS SELECT * FROM main.detections WHERE {' AND '.join(det_clauses)}"
    )
    has_zm = conn.execute(
        "SELECT 1 FROM main.sqlite_master WHERE type='table' AND name='zone_metrics'"
    ).fetchone()
    if has_zm:
        conn.execute(
            f"CREATE TEMP VIEW zone_metrics AS SELECT * FROM main.zone_metrics WHERE {' AND '.join(zm_clauses)}"
        )


def _sanitize_select_sql(raw_sql: str) -> tuple[str, bool]:
    """Strip markdown fences and verify the query is a single read-only SELECT."""
    sql = raw_sql.strip()
    if sql.startswith("```"):
        lines = [ln for ln in sql.splitlines() if not ln.strip().startswith("```")]
        sql = "\n".join(lines).strip()
    if sql.lower().startswith("sql"):
        sql = sql[3:].strip()
    sql = sql.rstrip(";").strip()

    if not sql:
        return "", False
    # Disallow stacked/multi-statements
    if ";" in sql:
        return sql, False
    tokens = sql.split()
    if not tokens or tokens[0].upper() != "SELECT":
        return sql, False
    if _DISALLOWED_SQL_RE.search(sql):
        return sql, False
    return sql, True


def _build_evidence_from_rows(
    conn: sqlite3.Connection,
    result_rows: list[dict[str, Any]],
    camera_filter: Optional[str],
    time_range: Optional[Tuple[float, float]],
    limit: int = 6,
) -> list[dict[str, Any]]:
    """
    Extract verified visual evidence citations from SQL result rows.
    If the SQL query was an aggregate lacking crop_path/bbox_json, fetch
    supporting detection rows strictly matching the returned zones/cameras.
    """
    evidence: list[dict[str, Any]] = []
    for row in result_rows:
        crop = _normalize_crop_path(row.get("crop_path", row.get("sample_crop_path")))
        ts = row.get("timestamp_sec", row.get("window_start_sec"))
        cam = row.get("camera_id")
        zid = row.get("zone_id")
        bbox = row.get("bbox_json")
        if any(v is not None for v in (crop, bbox, cam, ts)):
            evidence.append(
                {
                    "camera_id": cam,
                    "timestamp_sec": ts,
                    "zone_id": zid,
                    "crop_path": crop,
                    "bbox_json": bbox,
                }
            )

    has_crops = any(e.get("crop_path") for e in evidence)
    if has_crops:
        return evidence[:limit]

    # Aggregate SQL returned rows without crop_path/bbox_json -> look up matching
    # ground-truth rows in `detections` for the zones/cameras returned.
    zones = sorted({r["zone_id"] for r in result_rows if r.get("zone_id")})
    cams = sorted({r["camera_id"] for r in result_rows if r.get("camera_id")})

    clauses = ["1=1"]
    params: list[Any] = []
    if zones:
        placeholders = ",".join("?" for _ in zones)
        clauses.append(f"zone_id IN ({placeholders})")
        params.extend(zones)
    if camera_filter and camera_filter != "ALL":
        clauses.append("camera_id = ?")
        params.append(camera_filter)
    elif cams:
        placeholders = ",".join("?" for _ in cams)
        clauses.append(f"camera_id IN ({placeholders})")
        params.extend(cams)
    if time_range and len(time_range) == 2:
        clauses.append("timestamp_sec >= ? AND timestamp_sec <= ?")
        params.extend([float(time_range[0]), float(time_range[1])])

    sql = (
        "SELECT camera_id, timestamp_sec, zone_id, crop_path, bbox_json "
        f"FROM detections WHERE {' AND '.join(clauses)} "
        "ORDER BY CASE WHEN speed_mps IS NULL THEN 1 ELSE 0 END, speed_mps ASC "
        "LIMIT ?"
    )
    params.append(limit)
    det_rows = conn.execute(sql, params).fetchall()
    if not det_rows:
        return evidence[:limit]

    return [
        {
            "camera_id": r["camera_id"],
            "timestamp_sec": r["timestamp_sec"],
            "zone_id": r["zone_id"],
            "crop_path": _normalize_crop_path(r["crop_path"]),
            "bbox_json": r["bbox_json"],
        }
        for r in det_rows
    ]


# ===================================================================
# 3.  ask_campus_ai
# ===================================================================
def ask_campus_ai(
    user_question: str,
    db_path: str = DEFAULT_DB,
    camera_filter: Optional[str] = None,
    time_range: Optional[Tuple[float, float]] = None,
) -> dict[str, Any]:
    """
    Two-step RAG pipeline using local Ollama (qwen2.5:7b):
      Step 1 – LLM writes a read-only SQL SELECT from Schema A.
      Step 2 – Execute the SQL; if 0 rows return deterministic zero-hallucination
               fallback; otherwise ask LLM to summarise ONLY the returned rows.

    Returns:
        {
            "answer": str,
            "sql": str,
            "grounding_status": str,
            "backend_mode": str,
            "evidence": [
                {
                    "camera_id": str | None,
                    "timestamp_sec": float | None,
                    "zone_id": str | None,
                    "crop_path": str | None,
                    "bbox_json": str | None,
                }, ...
            ],
        }
    """
    db_path = db_path or DEFAULT_DB

    if not user_question or not user_question.strip():
        return {
            "answer": "Please enter a question about campus footfall, zones, speeds, or congestion.",
            "sql": "",
            "grounding_status": "EMPTY_QUERY",
            "backend_mode": "OLLAMA_TEXT_TO_SQL",
            "evidence": [],
        }

    if not os.path.exists(db_path):
        return {
            "answer": f"Surveillance database not found at {db_path}.",
            "sql": "",
            "grounding_status": "DATABASE_NOT_FOUND",
            "backend_mode": "OLLAMA_TEXT_TO_SQL",
            "evidence": [],
        }

    # Build optional UI filter instructions for SQL generation
    scope_hints: list[str] = []
    if camera_filter and camera_filter != "ALL":
        scope_hints.append(f"- Restrict results to camera_id = '{camera_filter}'.")
    if time_range and len(time_range) == 2:
        t_min, t_max = float(time_range[0]), float(time_range[1])
        scope_hints.append(
            f"- Restrict detections to timestamp_sec BETWEEN {t_min} AND {t_max} "
            f"(or zone_metrics to window_start_sec >= {t_min} AND window_end_sec <= {t_max})."
        )
    scope_block = "\n".join(scope_hints) if scope_hints else "- Query across all cameras and timestamps unless the user specifies otherwise."

    # Tell the model what time span is actually indexed, otherwise it invents
    # clock times that no row can match and the query returns 0 rows.
    time_bounds = _fetch_time_bounds(db_path)
    if time_bounds:
        lo, hi = time_bounds
        if lo >= 3600:
            convention = "SECONDS SINCE MIDNIGHT (wall-clock)"
        elif hi < 3600:
            convention = "VIDEO-RELATIVE seconds since frame 0"
        else:
            convention = "MIXED: some rows video-relative, some since midnight"
        time_context = (
            f"- Indexed range: MIN(window_start_sec) = {lo:.1f} ({_clock(lo)}) to "
            f"MAX(window_end_sec) = {hi:.1f} ({_clock(hi)}) -> {convention}.\n"
            f"  A clock time in the question is only answerable if it falls inside this range."
        )
    else:
        time_context = "- `zone_metrics` holds no rows yet, so no time window is indexed."

    wall_clock = bool(time_bounds and time_bounds[0] >= 3600)
    clock_note = (
        "Timestamps are seconds since midnight, so state them on a 12-hour clock "
        "(46800 -> 1:00 PM, 47700 -> 1:15 PM)."
        if wall_clock
        else "Timestamps are video-relative seconds since the clip started; report them as seconds."
    )

    # ---- Step 1: SQL generation ----------------------------------------
    sql_prompt = f"""\
You are an expert SQLite analyst. The database has the following schema:

{SCHEMA_TEXT}

How TIME is stored in this database (read this before writing any WHERE clause):
- `zone_metrics.window_start_sec`, `zone_metrics.window_end_sec` and `detections.timestamp_sec`
  are REAL numbers of SECONDS. They are not dates, not datetimes, and not text.
- Depending on how the clip was ingested they are either SECONDS SINCE MIDNIGHT
  (1:00 PM = 46800, 1:15 PM = 47700, 12:00 PM = 43200) OR VIDEO-RELATIVE seconds
  since frame 0 (every value below 3600).
{time_context}
- Convert a clock time in the question with hour*3600 + minute*60 + second on a
  24-hour clock: "1:00 PM" -> 13:00 -> 46800, "1:15 PM" -> 47700.
- To hit a point in time, select the 10-second window containing it:
  `window_start_sec <= 46800 AND window_end_sec > 46800`. For a period such as
  "between 1:00 PM and 1:30 PM", use `window_end_sec > 46800 AND window_start_sec < 48600`.
- If the indexed range above is video-relative, subtract its start from the clock
  seconds to get the matching value instead of using 46800 directly.
- Never filter on a timestamp outside the indexed range above.

Active operator scope:
{scope_block}

The user asks: "{user_question.strip()}"

Rules:
1. Output ONLY a single valid read-only SQLite SELECT query that answers the question.
2. Do NOT include any explanation, markdown fences, or comments.
3. Only SELECT statements are allowed — no INSERT, UPDATE, DELETE, DROP, ALTER, or PRAGMA.
4. When selecting individual rows from `detections`, include camera_id, timestamp_sec, zone_id, bbox_json, and crop_path.
5. Limit output rows with LIMIT 50.
6. `zone_id` holds human-readable names such as Hall_A, Hall_B, Main_Corridor. The words
   "hall", "zone", "corridor", "area" and "space" all mean `zone_id`; group by it rather than
   guessing a literal name, unless the user named one.
7. For "which hall/zone was full, most crowded, busiest, or had the most people", query
   `zone_metrics` and ORDER BY density_ppm2 DESC (fall back to headcount DESC), LIMIT 1,
   scoped to the requested time. Do not count `detections` rows for crowding.
"""
    try:
        raw_sql = _ollama_generate(sql_prompt, temperature=0.0)
    except requests.RequestException as exc:
        return {
            "answer": (
                f"Local Ollama service error ({OLLAMA_URL}, model={MODEL}): {exc}. "
                "Ensure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull qwen2.5:7b`)."
            ),
            "sql": "",
            "grounding_status": "OLLAMA_UNAVAILABLE",
            "backend_mode": "OLLAMA_TEXT_TO_SQL",
            "evidence": [],
        }

    sql, is_safe = _sanitize_select_sql(raw_sql)
    if not is_safe:
        return {
            "answer": "The model produced an unsafe or invalid query. Only single SELECT statements are permitted.",
            "sql": sql,
            "grounding_status": "INVALID_SQL",
            "backend_mode": "OLLAMA_TEXT_TO_SQL",
            "evidence": [],
        }

    # ---- Execute (strictly scoped via TEMP VIEWs) ----------------------
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        _apply_scope_temp_views(conn, camera_filter=camera_filter, time_range=time_range)
        cursor = conn.execute(sql)
        result_rows = [dict(r) for r in cursor.fetchall()]

        # ---- No rows -> deterministic reply, skip second LLM call ------
        if not result_rows:
            return {
                "answer": "No verified visual evidence found in the indexed feeds.",
                "sql": sql,
                "grounding_status": "NO_DATA_MATCH",
                "backend_mode": "OLLAMA_TEXT_TO_SQL",
                "evidence": [],
            }

        evidence = _build_evidence_from_rows(
            conn, result_rows, camera_filter=camera_filter, time_range=time_range
        )
    except sqlite3.Error as exc:
        return {
            "answer": f"SQL execution error: {exc}",
            "sql": sql,
            "grounding_status": "SQL_ERROR",
            "backend_mode": "OLLAMA_TEXT_TO_SQL",
            "evidence": [],
        }
    finally:
        conn.close()

    # ---- Step 2: Summarise rows ----------------------------------------
    rows_for_prompt = result_rows[:50]
    rows_text = json.dumps(rows_for_prompt, indent=2, default=str)

    summary_prompt = f"""\
You are a concise campus-safety analyst. The user asked: "{user_question.strip()}"

The following rows were returned from the campus vision database:
{rows_text}

Summarise ONLY the information present in these rows in 2–3 concise
sentences. Do NOT invent data that is not in the rows. Mention specific
camera IDs, zones, timestamps, and counts where relevant.
{clock_note}
"""
    try:
        summary = _ollama_generate(summary_prompt, temperature=0.3)
    except requests.RequestException:
        summary = (
            f"Verified {len(result_rows)} matching record(s) from SQLite. "
            f"Top result: {json.dumps(result_rows[0], default=str)}"
        )

    return {
        "answer": summary,
        "sql": sql,
        "grounding_status": "VERIFIED_DB_GROUNDED",
        "backend_mode": "OLLAMA_TEXT_TO_SQL",
        "evidence": evidence,
    }


# ===================================================================
# CLI smoke-test
# ===================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Campus Vision query engine")
    parser.add_argument(
        "--aggregate", action="store_true",
        help="Run aggregate_metrics and exit.",
    )
    parser.add_argument(
        "--ask", type=str, default=None,
        help='Natural-language question, e.g. "Where is the worst bottleneck?"',
    )
    parser.add_argument(
        "--db", type=str, default=DEFAULT_DB,
        help="Path to campus_vision.db",
    )
    args = parser.parse_args()

    if args.aggregate:
        n = aggregate_metrics(args.db)
        print(f"[query_engine] Wrote {n} zone_metrics windows.")

    if args.ask:
        result = ask_campus_ai(args.ask, db_path=args.db)
        print(json.dumps(result, indent=2, default=str))

    if not args.aggregate and not args.ask:
        parser.print_help()
