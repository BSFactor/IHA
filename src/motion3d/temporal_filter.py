from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

Vec3 = Tuple[float, float, float]


def ema_vec3(current: Vec3, previous: Vec3, alpha: float) -> Vec3:
    return (
        alpha * current[0] + (1.0 - alpha) * previous[0],
        alpha * current[1] + (1.0 - alpha) * previous[1],
        alpha * current[2] + (1.0 - alpha) * previous[2],
    )


def smooth_joint_positions(frames: Iterable[dict], *, alpha: float = 0.35) -> List[dict]:
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")

    output: List[dict] = []
    prev_pos: Dict[str, Vec3] = {}
    for frame in frames:
        new_frame = {
            "frame": int(frame["frame"]),
            "joints": {},
            "contacts": dict(frame.get("contacts", {})),
        }
        for joint_name, state in frame["joints"].items():
            pos = state.get("position")
            conf = float(state.get("confidence", 0.0))
            if pos is None:
                new_frame["joints"][joint_name] = {"position": None, "confidence": conf}
                continue
            current = (float(pos[0]), float(pos[1]), float(pos[2]))
            if joint_name in prev_pos:
                smoothed = ema_vec3(current, prev_pos[joint_name], alpha)
            else:
                smoothed = current
            prev_pos[joint_name] = smoothed
            new_frame["joints"][joint_name] = {
                "position": [smoothed[0], smoothed[1], smoothed[2]],
                "confidence": conf,
            }
        output.append(new_frame)
    return output

