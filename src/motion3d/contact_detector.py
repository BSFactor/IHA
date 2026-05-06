from __future__ import annotations

from typing import Dict, List, Tuple

Vec3 = Tuple[float, float, float]


def _extract_foot_state(frame: dict, joint_name: str, fallback_name: str) -> tuple[Vec3 | None, float]:
    joint = frame["joints"].get(joint_name, {})
    fallback = frame["joints"].get(fallback_name, {})
    pos = joint.get("position") if joint.get("position") is not None else fallback.get("position")
    conf = float(max(joint.get("confidence", 0.0), fallback.get("confidence", 0.0)))
    if pos is None:
        return None, conf
    return (float(pos[0]), float(pos[1]), float(pos[2])), conf


def _foot_contact_series(
    positions: List[Vec3 | None],
    confidences: List[float],
    *,
    velocity_threshold: float,
    min_confidence: float,
    min_persist_frames: int,
) -> List[bool]:
    ys = [p[1] for p in positions if p is not None]
    ground = min(ys) if ys else 0.0
    height_threshold = 0.08
    out = [False] * len(positions)
    streak = 0
    for i, pos in enumerate(positions):
        if pos is None or confidences[i] < min_confidence:
            streak = 0
            out[i] = False
            continue
        prev = positions[i - 1] if i > 0 else pos
        if prev is None:
            prev = pos
        vel = ((pos[0] - prev[0]) ** 2 + (pos[1] - prev[1]) ** 2 + (pos[2] - prev[2]) ** 2) ** 0.5
        near_ground = abs(pos[1] - ground) <= height_threshold
        candidate = vel <= velocity_threshold and near_ground
        if candidate:
            streak += 1
        else:
            streak = max(0, streak - 1)
        out[i] = streak >= min_persist_frames
    return out


def detect_contacts(
    frames: List[dict],
    *,
    velocity_threshold: float = 0.04,
    min_confidence: float = 0.25,
    min_persist_frames: int = 2,
) -> List[dict]:
    left_positions: List[Vec3 | None] = []
    right_positions: List[Vec3 | None] = []
    left_conf: List[float] = []
    right_conf: List[float] = []

    for frame in frames:
        lpos, lconf = _extract_foot_state(frame, "left_foot", "left_ankle")
        rpos, rconf = _extract_foot_state(frame, "right_foot", "right_ankle")
        left_positions.append(lpos)
        right_positions.append(rpos)
        left_conf.append(lconf)
        right_conf.append(rconf)

    left_series = _foot_contact_series(
        left_positions,
        left_conf,
        velocity_threshold=velocity_threshold,
        min_confidence=min_confidence,
        min_persist_frames=min_persist_frames,
    )
    right_series = _foot_contact_series(
        right_positions,
        right_conf,
        velocity_threshold=velocity_threshold,
        min_confidence=min_confidence,
        min_persist_frames=min_persist_frames,
    )

    out: List[dict] = []
    for i, frame in enumerate(frames):
        new_frame = {
            "frame": int(frame["frame"]),
            "joints": frame["joints"],
            "contacts": {"left_foot": bool(left_series[i]), "right_foot": bool(right_series[i])},
        }
        out.append(new_frame)
    return out

