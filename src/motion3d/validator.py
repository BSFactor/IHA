from __future__ import annotations

import math
from typing import Dict, List, Tuple

from .canonical_schema import CANONICAL_JOINTS

Vec3 = Tuple[float, float, float]


def _is_vec3(value: object) -> bool:
    if not isinstance(value, list) or len(value) != 3:
        return False
    return all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in value)


def validate_canonical_motion(payload: dict) -> dict:
    errors: List[str] = []
    warnings: List[str] = []
    missing_counts: Dict[str, int] = {name: 0 for name in CANONICAL_JOINTS}
    jumps: List[tuple[int, float]] = []
    scales: List[float] = []
    left_right_inversions = 0

    fps = payload.get("fps")
    if not isinstance(fps, (int, float)) or float(fps) <= 0:
        errors.append("fps must be a positive number")

    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        errors.append("frames must be a non-empty list")
        return {
            "ok": False,
            "errors": errors,
            "warnings": warnings,
            "frame_count": 0,
            "missing_joint_counts": missing_counts,
            "worst_jump_frames": [],
            "scale_summary": {},
        }

    prev_root: Vec3 | None = None
    for i, frame in enumerate(frames):
        joints = frame.get("joints", {})
        if "root" not in joints:
            errors.append(f"frame {i}: root joint missing")
        for joint_name in CANONICAL_JOINTS:
            state = joints.get(joint_name)
            if state is None:
                missing_counts[joint_name] += 1
                continue
            conf = state.get("confidence", 0.0)
            if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
                errors.append(f"frame {i}: joint {joint_name} has invalid confidence")
            pos = state.get("position")
            if pos is None:
                missing_counts[joint_name] += 1
            elif not _is_vec3(pos):
                errors.append(f"frame {i}: joint {joint_name} has invalid position")

        contacts = frame.get("contacts", {})
        for foot in ("left_foot", "right_foot"):
            if foot not in contacts or not isinstance(contacts[foot], bool):
                errors.append(f"frame {i}: contact {foot} must be boolean")

        root_pos = joints.get("root", {}).get("position") if isinstance(joints.get("root"), dict) else None
        if _is_vec3(root_pos):
            root_vec = (float(root_pos[0]), float(root_pos[1]), float(root_pos[2]))
            if prev_root is not None:
                jump = (
                    (root_vec[0] - prev_root[0]) ** 2
                    + (root_vec[1] - prev_root[1]) ** 2
                    + (root_vec[2] - prev_root[2]) ** 2
                ) ** 0.5
                jumps.append((i, jump))
            prev_root = root_vec

        head = joints.get("head", {}).get("position") if isinstance(joints.get("head"), dict) else None
        pelvis = joints.get("pelvis", {}).get("position") if isinstance(joints.get("pelvis"), dict) else None
        if _is_vec3(head) and _is_vec3(pelvis):
            h = (
                (float(head[0]) - float(pelvis[0])) ** 2
                + (float(head[1]) - float(pelvis[1])) ** 2
                + (float(head[2]) - float(pelvis[2])) ** 2
            ) ** 0.5
            scales.append(h)

        ls = joints.get("left_shoulder", {}).get("position") if isinstance(joints.get("left_shoulder"), dict) else None
        rs = joints.get("right_shoulder", {}).get("position") if isinstance(joints.get("right_shoulder"), dict) else None
        if _is_vec3(ls) and _is_vec3(rs) and float(ls[0]) > float(rs[0]):
            left_right_inversions += 1

    if jumps:
        worst_jump = max(jumps, key=lambda x: x[1])[1]
        if worst_jump > 1.5:
            warnings.append(f"Large frame-to-frame jump detected: {worst_jump:.3f}")

    if scales:
        min_scale = min(scales)
        max_scale = max(scales)
        if min_scale <= 0.05 or max_scale >= 6.0:
            warnings.append(f"Body scale out of expected range min={min_scale:.3f} max={max_scale:.3f}")
        if max_scale / max(min_scale, 1e-6) > 3.0:
            warnings.append("Body scale drift is high across frames")

    if left_right_inversions > len(frames) * 0.8:
        warnings.append("Left/right shoulder ordering appears inverted for most frames")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "frame_count": len(frames),
        "missing_joint_counts": missing_counts,
        "worst_jump_frames": sorted(jumps, key=lambda x: x[1], reverse=True)[:5],
        "scale_summary": {
            "min": min(scales) if scales else None,
            "max": max(scales) if scales else None,
            "mean": (sum(scales) / len(scales)) if scales else None,
        },
    }

