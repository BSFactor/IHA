from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from src.motion3d.canonical_schema import CANONICAL_SKELETON_EDGES


def write_interactive_3d_plot_html(
    motion_payload: dict,
    out_path: str | Path,
    *,
    trace_joints: List[str] | None = None,
    fps_override: float | None = None,
    min_confidence: float = 0.0,
) -> Path:
    frames = list(motion_payload.get("frames", []))
    if not frames:
        raise RuntimeError("canonical motion payload has no frames")

    fps = float(fps_override) if fps_override and fps_override > 0 else float(motion_payload.get("fps", 30))
    trace_names = trace_joints or ["pelvis", "head", "left_wrist", "right_wrist", "left_foot", "right_foot"]

    serialized = {
        "fps": fps,
        "minConfidence": float(min_confidence),
        "edges": CANONICAL_SKELETON_EDGES,
        "traceJoints": trace_names,
        "frames": frames,
    }

    out = Path(out_path)
    if out.suffix.lower() != ".html":
        out = out.with_suffix(".html")
    out.parent.mkdir(parents=True, exist_ok=True)

    html = _build_html(serialized)
    out.write_text(html, encoding="utf-8")
    return out


def _build_html(payload: Dict[str, object]) -> str:
    motion_json = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Canonical 3D Motion Plot</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg: #0f1216;
      --panel: #171c22;
      --text: #e9edf1;
      --muted: #98a4b2;
      --accent: #46c2ff;
    }}
    body {{
      margin: 0;
      background: radial-gradient(circle at 20% -10%, #1e2733 0%, var(--bg) 55%);
      color: var(--text);
      font-family: "Segoe UI", Roboto, sans-serif;
    }}
    .wrap {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 14px;
    }}
    .toolbar {{
      display: grid;
      grid-template-columns: auto 1fr auto auto;
      gap: 10px;
      align-items: center;
      background: var(--panel);
      border: 1px solid #2b3340;
      border-radius: 10px;
      padding: 10px;
      margin-bottom: 10px;
    }}
    button {{
      border: 1px solid #3d4a5d;
      background: #202834;
      color: var(--text);
      border-radius: 8px;
      padding: 7px 12px;
      cursor: pointer;
      font-weight: 600;
    }}
    button:hover {{ border-color: var(--accent); }}
    input[type="range"] {{ width: 100%; }}
    .meta {{ color: var(--muted); font-size: 13px; white-space: nowrap; }}
    #plot {{
      width: 100%;
      height: 78vh;
      min-height: 620px;
      border: 1px solid #2b3340;
      border-radius: 10px;
      background: #11161d;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="toolbar">
      <button id="playBtn">Play</button>
      <input id="frameSlider" type="range" min="0" max="0" value="0" step="1" />
      <div class="meta" id="frameLabel">frame: 0</div>
      <div class="meta" id="fpsLabel">fps: 0</div>
    </div>
    <div id="plot"></div>
  </div>

  <script>
    const MOTION = {motion_json};
    const FRAMES = MOTION.frames || [];
    const EDGES = MOTION.edges || [];
    const TRACE_JOINTS = MOTION.traceJoints || [];
    const MIN_CONF = Number(MOTION.minConfidence || 0.0);
    const FPS = Math.max(1, Number(MOTION.fps || 30));
    const INTERVAL_MS = Math.max(1, Math.round(1000 / FPS));

    const slider = document.getElementById("frameSlider");
    const playBtn = document.getElementById("playBtn");
    const frameLabel = document.getElementById("frameLabel");
    const fpsLabel = document.getElementById("fpsLabel");
    fpsLabel.textContent = `fps: ${{FPS.toFixed(1)}}`;

    let currentIndex = 0;
    let playing = false;
    let timer = null;

    const colors = ["#7cd2ff", "#7effa7", "#f4e569", "#ff9e7f", "#b1a6ff", "#7fe6df", "#ffd37f"];

    function bounds3d() {{
      let xs = [], ys = [], zs = [];
      for (const frame of FRAMES) {{
        for (const state of Object.values(frame.joints || {{}})) {{
          const pos = state.position;
          const conf = Number(state.confidence || 0);
          if (!pos || conf < MIN_CONF) continue;
          xs.push(Number(pos[0]));
          ys.push(Number(pos[1]));
          zs.push(Number(pos[2]));
        }}
      }}
      if (!xs.length) return {{x:[-1,1], y:[-1,1], z:[0,2]}};
      const minX = Math.min(...xs), maxX = Math.max(...xs);
      const minY = Math.min(...ys), maxY = Math.max(...ys);
      const minZ = Math.min(...zs), maxZ = Math.max(...zs);
      const cx = (minX + maxX) * 0.5;
      const cy = (minY + maxY) * 0.5;
      const cz = (minZ + maxZ) * 0.5;
      const span = Math.max(maxX-minX, maxY-minY, maxZ-minZ, 1e-3);
      const half = span * 0.65;
      return {{
        x:[cx-half, cx+half],
        y:[cz-half, cz+half], // world z
        z:[cy-half, cy+half]  // world y
      }};
    }}

    const BOUNDS = bounds3d();

    function toPlotAxes(pos) {{
      // Plot axis convention: X=world x, Y=world z, Z=world y
      return [Number(pos[0]), Number(pos[2]), Number(pos[1])];
    }}

    function buildFrameData(frameIdx) {{
      const frame = FRAMES[frameIdx] || {{}};
      const joints = frame.joints || {{}};

      const ex = [], ey = [], ez = [];
      for (const [aName, bName] of EDGES) {{
        const a = joints[aName] || {{}};
        const b = joints[bName] || {{}};
        if (!a.position || !b.position) continue;
        if (Number(a.confidence || 0) < MIN_CONF || Number(b.confidence || 0) < MIN_CONF) continue;
        const [ax, ay, az] = toPlotAxes(a.position);
        const [bx, by, bz] = toPlotAxes(b.position);
        ex.push(ax, bx, null);
        ey.push(ay, by, null);
        ez.push(az, bz, null);
      }}

      const sx = [], sy = [], sz = [];
      for (const state of Object.values(joints)) {{
        if (!state.position || Number(state.confidence || 0) < MIN_CONF) continue;
        const [x, y, z] = toPlotAxes(state.position);
        sx.push(x); sy.push(y); sz.push(z);
      }}

      const traces = [];
      TRACE_JOINTS.forEach((jointName, i) => {{
        const tx = [], ty = [], tz = [];
        for (let k = 0; k <= frameIdx; k++) {{
          const s = (FRAMES[k].joints || {{}})[jointName] || {{}};
          if (!s.position || Number(s.confidence || 0) < MIN_CONF) continue;
          const [x, y, z] = toPlotAxes(s.position);
          tx.push(x); ty.push(y); tz.push(z);
        }}
        traces.push({{
          type: "scatter3d",
          mode: "lines",
          x: tx, y: ty, z: tz,
          name: jointName,
          line: {{width: 4, color: colors[i % colors.length]}},
          hoverinfo: "name"
        }});
      }});

      return [
        {{
          type: "scatter3d",
          mode: "lines",
          x: ex, y: ey, z: ez,
          name: "skeleton",
          line: {{width: 7, color: "#55d0ff"}},
          hoverinfo: "none"
        }},
        {{
          type: "scatter3d",
          mode: "markers",
          x: sx, y: sy, z: sz,
          name: "joints",
          marker: {{size: 4, color: "#8bff97"}},
          hoverinfo: "none"
        }},
        ...traces
      ];
    }}

    function frameNumber(frameIdx) {{
      const frame = FRAMES[frameIdx] || {{}};
      return Number(frame.frame ?? frameIdx);
    }}

    function layoutFor(frameIdx) {{
      return {{
        paper_bgcolor: "#11161d",
        plot_bgcolor: "#11161d",
        margin: {{l: 0, r: 0, b: 0, t: 40}},
        showlegend: true,
        legend: {{bgcolor: "rgba(0,0,0,0.2)", font: {{color: "#d8e2ee"}}}},
        scene: {{
          xaxis: {{title: "X (left/right)", range: BOUNDS.x, gridcolor: "#2d3746", zerolinecolor: "#3a4658", color: "#c3d0df"}},
          yaxis: {{title: "Z (forward/back)", range: BOUNDS.y, gridcolor: "#2d3746", zerolinecolor: "#3a4658", color: "#c3d0df"}},
          zaxis: {{title: "Y (up/down)", range: BOUNDS.z, gridcolor: "#2d3746", zerolinecolor: "#3a4658", color: "#c3d0df"}},
          aspectmode: "cube",
          camera: {{eye: {{x: 1.45, y: -1.75, z: 1.1}}}}
        }},
        title: {{text: `Canonical 3D Motion Plot | frame=${{frameNumber(frameIdx)}}`, font: {{color: "#e8edf5"}}}}
      }};
    }}

    function renderFrame(frameIdx) {{
      const clamped = Math.max(0, Math.min(FRAMES.length - 1, frameIdx));
      currentIndex = clamped;
      slider.value = String(clamped);
      frameLabel.textContent = `frame: ${{frameNumber(clamped)}} (${{clamped + 1}}/${{FRAMES.length}})`;
      Plotly.react("plot", buildFrameData(clamped), layoutFor(clamped), {{displaylogo: false, responsive: true}});
    }}

    function stopPlay() {{
      if (timer) {{
        clearInterval(timer);
        timer = null;
      }}
      playing = false;
      playBtn.textContent = "Play";
    }}

    function startPlay() {{
      stopPlay();
      playing = true;
      playBtn.textContent = "Pause";
      timer = setInterval(() => {{
        if (currentIndex >= FRAMES.length - 1) {{
          stopPlay();
          return;
        }}
        renderFrame(currentIndex + 1);
      }}, INTERVAL_MS);
    }}

    slider.max = String(Math.max(0, FRAMES.length - 1));
    slider.addEventListener("input", () => {{
      stopPlay();
      renderFrame(Number(slider.value || "0"));
    }});

    playBtn.addEventListener("click", () => {{
      if (playing) stopPlay();
      else startPlay();
    }});

    window.addEventListener("keydown", (ev) => {{
      if (ev.code === "Space") {{
        ev.preventDefault();
        if (playing) stopPlay();
        else startPlay();
      }} else if (ev.key === "ArrowRight") {{
        stopPlay();
        renderFrame(currentIndex + 1);
      }} else if (ev.key === "ArrowLeft") {{
        stopPlay();
        renderFrame(currentIndex - 1);
      }}
    }});

    renderFrame(0);
  </script>
</body>
</html>
"""
