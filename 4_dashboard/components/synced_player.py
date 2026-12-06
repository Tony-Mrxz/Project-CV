"""
4_dashboard/components/synced_player.py
---------------------------------------
Zero-lag client-side synchronized CCTV video (with bounding boxes) and
dynamic 2D metric floorplan thermal heatmap player.
"""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Dict, List

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from utils.analytics import load_zones_from_json

_ZONE_COLORS = ["#00e5ff", "#00e676", "#ff9100", "#d2a8ff", "#ff7b72"]


@st.cache_data(show_spinner=False)
def _encode_sampled_frames(
    frame_paths: tuple[str, ...], max_width: int = 560, quality: int = 72
) -> list[str]:
    """Read and resize annotated split frames into compact base64 JPEG data URIs."""
    encoded: list[str] = []
    for path in frame_paths:
        img = cv2.imread(path)
        if img is None:
            encoded.append("")
            continue
        h, w = img.shape[:2]
        if w > max_width:
            scale = max_width / float(w)
            img = cv2.resize(
                img,
                (max_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            encoded.append("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"))
        else:
            encoded.append("")
    return encoded


def _compute_bounds(df: pd.DataFrame, zones: list[dict]) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    if df is not None and not df.empty and "floor_x" in df.columns and "floor_y" in df.columns:
        valid = df[["floor_x", "floor_y"]].dropna()
        xs.extend(valid["floor_x"].astype(float).tolist())
        ys.extend(valid["floor_y"].astype(float).tolist())
    for z in zones:
        for px, py in z.get("polygon", []):
            xs.append(float(px))
            ys.append(float(py))
    if not xs or not ys:
        return [0.0, 20.0], [0.0, 15.0]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    pad_x = max(1.0, (xmax - xmin) * 0.12)
    pad_y = max(1.0, (ymax - ymin) * 0.12)
    x_lo = 0.0 if 0.0 <= xmin <= pad_x else xmin - pad_x
    y_lo = 0.0 if 0.0 <= ymin <= pad_y else ymin - pad_y
    return [round(x_lo, 2), round(xmax + pad_x, 2)], [round(y_lo, 2), round(ymax + pad_y, 2)]


def render_synced_video_player(
    split_frames: List[Dict[str, Any]],
    df_filtered: pd.DataFrame,
    camera_id: str,
    colormap: str = "inferno",
    max_frames_in_player: int = 100,
) -> None:
    """
    Render a single-button Play/Pause video player showing annotated detection frames
    on the left and a locked real-time 2D metric floorplan thermal heatmap on the right.
    """
    if not split_frames:
        return

    # Uniformly sample up to `max_frames_in_player` frames across the clip for instant load
    if len(split_frames) > max_frames_in_player:
        indices = np.linspace(0, len(split_frames) - 1, max_frames_in_player, dtype=int)
        sampled = [split_frames[i] for i in indices.tolist()]
    else:
        sampled = list(split_frames)

    frame_cam = str(sampled[0]["camera_id"])
    frame_paths = tuple(str(f["path"]) for f in sampled)
    encoded_imgs = _encode_sampled_frames(frame_paths)

    # Group detections by timestamp once for O(1) lookup per frame
    det_by_ts: dict[float, list[dict]] = {}
    if df_filtered is not None and not df_filtered.empty:
        work = df_filtered
        if "camera_id" in work.columns:
            work = work[work["camera_id"] == frame_cam]
        for _, row in work.iterrows():
            ts_key = round(float(row["timestamp_sec"]), 3)
            fx = row.get("floor_x")
            fy = row.get("floor_y")
            if pd.isna(fx) or pd.isna(fy):
                continue
            det_by_ts.setdefault(ts_key, []).append(
                {
                    "x": round(float(fx), 3),
                    "y": round(float(fy), 3),
                    "id": int(row["track_id"]) if pd.notna(row.get("track_id")) else 0,
                    "occ": int(row.get("is_occluded") or 0),
                }
            )

    json_zones = load_zones_from_json()
    cam_zones = [z for z in json_zones if not z.get("cam_id") or z["cam_id"] == frame_cam]
    x_range, y_range = _compute_bounds(df_filtered, cam_zones)

    frames_payload = []
    for f, data_uri in zip(sampled, encoded_imgs):
        ts_key = round(float(f["timestamp_sec"]), 3)
        pts = det_by_ts.get(ts_key, [])
        if not pts and det_by_ts:
            # Nearest timestamp within 2ms tolerance
            for k, v in det_by_ts.items():
                if abs(k - ts_key) <= 0.002:
                    pts = v
                    break
        frames_payload.append(
            {
                "idx": int(f["frame_idx"]),
                "ts": round(float(f["timestamp_sec"]), 3),
                "img": data_uri,
                "pts": pts,
            }
        )

    zones_payload = [
        {
            "label": str(z.get("label") or z.get("zone_id") or f"ZONE_{i}").upper(),
            "poly": [[float(p[0]), float(p[1])] for p in z.get("polygon", [])],
            "color": _ZONE_COLORS[i % len(_ZONE_COLORS)],
        }
        for i, z in enumerate(cam_zones)
    ]

    cmap_choice = colormap if colormap in ("inferno", "jet", "viridis") else "inferno"

    html_doc = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    background: transparent;
    color: #c9d1d9;
    font-family: Arial, Helvetica, sans-serif;
  }}
  .ctrl-bar {{
    display: flex;
    align-items: center;
    gap: 14px;
    background: #131720;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 12px;
  }}
  .play-btn {{
    background: #1f6feb;
    color: #ffffff;
    border: 1px solid #388bfd;
    border-radius: 8px;
    padding: 8px 20px;
    font-size: 0.88rem;
    font-weight: 700;
    cursor: pointer;
    min-width: 128px;
    font-family: Arial, Helvetica, sans-serif;
  }}
  .play-btn:hover {{
    background: #388bfd;
  }}
  .play-btn.playing {{
    background: #21262d;
    color: #00e5ff;
    border-color: #00e5ff;
  }}
  .progress-wrap {{
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
  .progress-meta {{
    display: flex;
    justify-content: space-between;
    font-size: 0.76rem;
    color: #8b949e;
    font-family: 'Courier New', Courier, monospace;
  }}
  .track-bg {{
    width: 100%;
    height: 7px;
    background: #21262d;
    border-radius: 999px;
    overflow: hidden;
  }}
  .track-fill {{
    height: 100%;
    width: 0%;
    background: #00e5ff;
    border-radius: 999px;
    transition: width 0.05s linear;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }}
  .panel-hdr {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
  }}
  .panel-title {{
    font-size: 1.05rem;
    font-weight: 600;
    color: #c9d1d9;
  }}
  .pill {{
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.72rem;
    font-family: 'Courier New', Courier, monospace;
  }}
  .pill-blue {{ color: #58a6ff; }}
  .pill-orange {{ color: #ff9100; }}
  .media-box {{
    background: #131720;
    border: 1px solid #30363d;
    border-radius: 10px;
    overflow: hidden;
    aspect-ratio: 16 / 10;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .media-box img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
  }}
  .media-box canvas {{
    width: 100%;
    height: 100%;
    display: block;
  }}
  .tele-card {{
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 9px 12px;
    margin-top: 8px;
    font-size: 0.76rem;
    color: #8b949e;
  }}
  .tele-top {{
    display: flex;
    justify-content: space-between;
    margin-bottom: 5px;
    font-family: 'Courier New', Courier, monospace;
    font-weight: 600;
  }}
  .tele-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }}
  .dot {{
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: #00e676;
    margin-right: 6px;
  }}
</style>
</head>
<body>
  <div class="ctrl-bar">
    <button id="playBtn" class="play-btn" onclick="togglePlay()">Play Video</button>
    <div class="progress-wrap">
      <div class="progress-meta">
        <span id="metaLeft">Frame #0 | t=0.00s</span>
        <span id="metaRight">1 / {len(frames_payload)}</span>
      </div>
      <div class="track-bg"><div id="progFill" class="track-fill"></div></div>
    </div>
  </div>

  <div class="grid-2">
    <div>
      <div class="panel-hdr">
        <div class="panel-title">CCTV Video Frame Preview</div>
        <div id="leftBadge" class="pill pill-blue">FRAME 0 | t=0.00s</div>
      </div>
      <div class="media-box">
        <img id="cctvImg" alt="CCTV Frame" />
      </div>
      <div class="tele-card">
        <div class="tele-top">
          <span style="color: #00e676;"><span class="dot"></span><span id="playStatus">READY (DETECTION BOXES ACTIVE)</span></span>
          <span style="color: #00e5ff;">CHANNEL: {frame_cam}</span>
        </div>
        <div class="tele-grid">
          <div><strong>Detector/Tracker:</strong> YOLOv11n-pose + ByteTrack</div>
          <div><strong>Preprocessing:</strong> LAB-CLAHE (L-channel)</div>
          <div><strong>Detections on Frame:</strong> <span id="detCount" style="color: #00e676;">0</span></div>
          <div><strong>Ankles / Occluded:</strong> <span id="occSplit" style="color: #ff9100;">0 / 0</span></div>
        </div>
      </div>
    </div>

    <div>
      <div class="panel-hdr">
        <div class="panel-title">2D Metric Floorplan Thermal View</div>
        <div id="rightBadge" class="pill pill-orange">FRAME 0 THERMAL VIEW</div>
      </div>
      <div class="media-box">
        <canvas id="heatCanvas" width="600" height="375"></canvas>
      </div>
      <div class="tele-card" style="border-left: 3px solid #58a6ff;">
        <strong style="color: #c9d1d9;">Real-Time Frame Sync:</strong>
        <span id="footText">Thermal hotspots and metric coordinates locked 1:1 to active video frame.</span>
      </div>
    </div>
  </div>

<script>
const FRAMES = {json.dumps(frames_payload)};
const ZONES = {json.dumps(zones_payload)};
const X_RANGE = {json.dumps(x_range)};
const Y_RANGE = {json.dumps(y_range)};
const CMAP_NAME = {json.dumps(cmap_choice)};

let curIdx = 0;
let isPlaying = false;
let timerId = null;

// Prebuild 256-entry RGB colormap lookup table
function makeLUT(name) {{
  const stops = name === "jet"
    ? [[0,0,128],[0,0,255],[0,255,255],[255,255,0],[255,0,0],[128,0,0]]
    : name === "viridis"
    ? [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]]
    : [[19,23,32],[58,15,111],[140,41,129],[222,73,104],[254,159,109],[252,253,191]];
  const lut = new Uint8ClampedArray(256 * 3);
  const segs = stops.length - 1;
  for (let i = 0; i < 256; i++) {{
    const t = (i / 255) * segs;
    const s = Math.min(segs - 1, Math.floor(t));
    const f = t - s;
    lut[i * 3]     = Math.round(stops[s][0] + (stops[s + 1][0] - stops[s][0]) * f);
    lut[i * 3 + 1] = Math.round(stops[s][1] + (stops[s + 1][1] - stops[s][1]) * f);
    lut[i * 3 + 2] = Math.round(stops[s][2] + (stops[s + 1][2] - stops[s][2]) * f);
  }}
  return lut;
}}

const LUT = makeLUT(CMAP_NAME);
const heatCanvas = document.getElementById("heatCanvas");
const ctx = heatCanvas.getContext("2d");
const offCanvas = document.createElement("canvas");
const GW = 84, GH = 56;
offCanvas.width = GW;
offCanvas.height = GH;
const offCtx = offCanvas.getContext("2d");

function renderHeatmap(frame) {{
  const W = heatCanvas.width, H = heatCanvas.height;
  const padL = 52, padR = 54, padT = 18, padB = 38;
  const pW = W - padL - padR;
  const pH = H - padT - padB;
  const xMin = X_RANGE[0], xMax = X_RANGE[1], xSpan = Math.max(0.1, xMax - xMin);
  const yMin = Y_RANGE[0], yMax = Y_RANGE[1], ySpan = Math.max(0.1, yMax - yMin);

  function toPxX(x) {{ return padL + ((x - xMin) / xSpan) * pW; }}
  function toPxY(y) {{ return padT + pH - ((y - yMin) / ySpan) * pH; }}

  ctx.fillStyle = "#0e1117";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#131720";
  ctx.fillRect(padL, padT, pW, pH);

  // Metric grid
  ctx.strokeStyle = "#21262d";
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);
  for (let g = 0; g <= 5; g++) {{
    const gx = padL + (pW * g) / 5;
    const gy = padT + (pH * g) / 5;
    ctx.beginPath(); ctx.moveTo(gx, padT); ctx.lineTo(gx, padT + pH); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(padL + pW, gy); ctx.stroke();
  }}
  ctx.setLineDash([]);

  // Thermal Gaussian field on offscreen grid
  const pts = frame.pts || [];
  if (pts.length > 0) {{
    const grid = new Float32Array(GW * GH);
    const sigma = Math.max(0.9, Math.max(xSpan, ySpan) * 0.065);
    const inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let maxV = 0.0;
    for (let gy = 0; gy < GH; gy++) {{
      const wy = yMax - (gy / (GH - 1)) * ySpan;
      for (let gx = 0; gx < GW; gx++) {{
        const wx = xMin + (gx / (GW - 1)) * xSpan;
        let sum = 0.0;
        for (let k = 0; k < pts.length; k++) {{
          const dx = wx - pts[k].x;
          const dy = wy - pts[k].y;
          sum += Math.exp(-(dx * dx + dy * dy) * inv2s2);
        }}
        grid[gy * GW + gx] = sum;
        if (sum > maxV) maxV = sum;
      }}
    }}
    const imgData = offCtx.createImageData(GW, GH);
    const d = imgData.data;
    const norm = maxV > 1e-6 ? 1.0 / maxV : 0.0;
    for (let i = 0; i < GW * GH; i++) {{
      const v = Math.min(1.0, grid[i] * norm);
      const ci = Math.min(255, Math.floor(v * 255));
      d[i * 4]     = LUT[ci * 3];
      d[i * 4 + 1] = LUT[ci * 3 + 1];
      d[i * 4 + 2] = LUT[ci * 3 + 2];
      d[i * 4 + 3] = Math.min(230, Math.floor(v * 235));
    }}
    offCtx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(offCanvas, padL, padT, pW, pH);
  }} else {{
    ctx.fillStyle = "#8b949e";
    ctx.font = "13px Arial, Helvetica, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("No Detections on Frame #" + frame.idx, padL + pW / 2, padT + pH / 2);
  }}

  // Zone polygons
  for (let z = 0; z < ZONES.length; z++) {{
    const zn = ZONES[z];
    if (!zn.poly || zn.poly.length < 3) continue;
    ctx.strokeStyle = zn.color;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    let cx = 0, cy = 0;
    for (let p = 0; p < zn.poly.length; p++) {{
      const px = toPxX(zn.poly[p][0]);
      const py = toPxY(zn.poly[p][1]);
      cx += px; cy += py;
      if (p === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }}
    ctx.closePath();
    ctx.stroke();
    ctx.setLineDash([]);
    cx /= zn.poly.length; cy /= zn.poly.length;
    ctx.font = "bold 10px Arial, Helvetica, sans-serif";
    const tw = ctx.measureText(zn.label).width + 10;
    ctx.fillStyle = "rgba(14,17,23,0.82)";
    ctx.fillRect(cx - tw / 2, cy - 8, tw, 16);
    ctx.strokeStyle = zn.color;
    ctx.lineWidth = 1;
    ctx.strokeRect(cx - tw / 2, cy - 8, tw, 16);
    ctx.fillStyle = zn.color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(zn.label, cx, cy);
  }}

  // Pedestrian floor coordinate markers + IDs
  ctx.font = "bold 10px 'Courier New', Courier, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (let k = 0; k < pts.length; k++) {{
    const px = toPxX(pts[k].x);
    const py = toPxY(pts[k].y);
    ctx.beginPath();
    ctx.arc(px, py, 4.2, 0, Math.PI * 2);
    ctx.fillStyle = pts[k].occ ? "#ff9100" : "#ffffff";
    ctx.fill();
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = "#0e1117";
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.fillText("ID:" + pts[k].id, px + 6, py - 4);
  }}

  // Plot border & axis labels
  ctx.strokeStyle = "#30363d";
  ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, pW, pH);
  ctx.fillStyle = "#8b949e";
  ctx.font = "10px Arial, Helvetica, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let g = 0; g <= 4; g++) {{
    const val = xMin + (xSpan * g) / 4;
    ctx.fillText(val.toFixed(1), padL + (pW * g) / 4, padT + pH + 5);
  }}
  ctx.fillText("Floor X Coordinate (meters)", padL + pW / 2, padT + pH + 20);

  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let g = 0; g <= 4; g++) {{
    const val = yMin + (ySpan * g) / 4;
    ctx.fillText(val.toFixed(1), padL - 6, padT + pH - (pH * g) / 4);
  }}

  // Vertical colorbar
  const cbX = W - padR + 12, cbW = 12;
  for (let y = 0; y < pH; y++) {{
    const ci = Math.min(255, Math.floor((1 - y / pH) * 255));
    ctx.fillStyle = "rgb(" + LUT[ci*3] + "," + LUT[ci*3+1] + "," + LUT[ci*3+2] + ")";
    ctx.fillRect(cbX, padT + y, cbW, 1);
  }}
  ctx.strokeStyle = "#30363d";
  ctx.strokeRect(cbX, padT, cbW, pH);
  ctx.fillStyle = "#8b949e";
  ctx.font = "9px Arial, Helvetica, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("1.0", cbX + cbW + 4, padT + 4);
  ctx.fillText("0.5", cbX + cbW + 4, padT + pH / 2);
  ctx.fillText("0.0", cbX + cbW + 4, padT + pH - 4);
}}

function showFrame(idx) {{
  const f = FRAMES[idx];
  if (!f) return;
  const imgEl = document.getElementById("cctvImg");
  if (f.img) imgEl.src = f.img;

  const tsStr = f.ts.toFixed(2) + "s";
  document.getElementById("leftBadge").textContent = "FRAME " + f.idx + " | t=" + tsStr;
  document.getElementById("rightBadge").textContent = "FRAME " + f.idx + " THERMAL VIEW";
  document.getElementById("metaLeft").textContent = "Frame #" + f.idx + " | t=" + tsStr;
  document.getElementById("metaRight").textContent = (idx + 1) + " / " + FRAMES.length;
  document.getElementById("progFill").style.width = (((idx + 1) / FRAMES.length) * 100).toFixed(1) + "%";

  const pts = f.pts || [];
  let occ = 0;
  for (let i = 0; i < pts.length; i++) if (pts[i].occ) occ++;
  const clear = pts.length - occ;
  document.getElementById("detCount").textContent = String(pts.length);
  document.getElementById("occSplit").textContent = clear + " / " + occ;
  document.getElementById("footText").textContent =
    "Frame #" + f.idx + " (t=" + tsStr + "): " + pts.length + " tracked pedestrian(s) projected onto [" +
    X_RANGE[0].toFixed(1) + "m, " + X_RANGE[1].toFixed(1) + "m] x [" + Y_RANGE[0].toFixed(1) + "m, " + Y_RANGE[1].toFixed(1) + "m].";

  renderHeatmap(f);
}}

function togglePlay() {{
  const btn = document.getElementById("playBtn");
  const statusEl = document.getElementById("playStatus");
  if (isPlaying) {{
    isPlaying = false;
    clearInterval(timerId);
    timerId = null;
    btn.textContent = "Play Video";
    btn.classList.remove("playing");
    statusEl.textContent = "PAUSED (DETECTION BOXES ACTIVE)";
  }} else {{
    isPlaying = true;
    curIdx = 0;
    showFrame(0);
    btn.textContent = "Pause Video";
    btn.classList.add("playing");
    statusEl.textContent = "PLAYING SYNCED VIDEO + THERMAL";
    timerId = setInterval(() => {{
      curIdx = (curIdx + 1) % FRAMES.length;
      showFrame(curIdx);
    }}, 85);
  }}
}}

showFrame(0);
</script>
</body>
</html>
"""
    components.html(html_doc, height=595, scrolling=False)
