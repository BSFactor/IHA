from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List


def load_pose_file(path: str | Path) -> Dict[str, Any]:
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))

    if isinstance(payload, list):
        frames = payload
        container = {"frames": frames}
        mode = "frames_list"
    elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
        frames = payload["results"]
        container = payload
        mode = "results_list"
    elif isinstance(payload, dict) and isinstance(payload.get("frames"), list):
        frames = payload["frames"]
        container = payload
        mode = "frames_list"
    else:
        raise ValueError("Unsupported pose JSON format. Expected list, {'results': [...]}, or {'frames': [...]}.")

    return {
        "path": str(source),
        "container": container,
        "frames": frames,
        "mode": mode,
        "original_data": copy.deepcopy(container),
        "edited_data": copy.deepcopy(container),
    }


def extract_frames(data: Dict[str, Any], use_edited: bool = True) -> List[Dict[str, Any]]:
    container = data["edited_data"] if use_edited else data["original_data"]
    if data["mode"] == "results_list":
        return container["results"]
    return container["frames"]


def save_pose_file(data: Dict[str, Any], out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    edited = copy.deepcopy(data["edited_data"])
    if isinstance(edited, dict):
        edit_meta = edited.get("edit_meta")
        if not isinstance(edit_meta, dict):
            edit_meta = {}
        edit_meta["edited"] = True
        edited["edit_meta"] = edit_meta
    out.write_text(json.dumps(edited, indent=2), encoding="utf-8")
    return out

