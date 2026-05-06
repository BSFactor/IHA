from __future__ import annotations

from typing import Dict, Tuple

Vec2Conf = Tuple[float, float, float]


def _dist(a: Vec2Conf, b: Vec2Conf) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return (dx * dx + dy * dy) ** 0.5


def estimate_scale(keypoints: Dict[str, Vec2Conf], *, min_conf: float = 0.1) -> float:
    left_hip = keypoints.get("left_hip", (0.0, 0.0, 0.0))
    right_hip = keypoints.get("right_hip", (0.0, 0.0, 0.0))
    left_shoulder = keypoints.get("left_shoulder", (0.0, 0.0, 0.0))
    right_shoulder = keypoints.get("right_shoulder", (0.0, 0.0, 0.0))

    shoulder_mid = (
        (left_shoulder[0] + right_shoulder[0]) * 0.5,
        (left_shoulder[1] + right_shoulder[1]) * 0.5,
        min(left_shoulder[2], right_shoulder[2]),
    )
    hip_mid = (
        (left_hip[0] + right_hip[0]) * 0.5,
        (left_hip[1] + right_hip[1]) * 0.5,
        min(left_hip[2], right_hip[2]),
    )

    if shoulder_mid[2] >= min_conf and hip_mid[2] >= min_conf:
        torso = _dist(shoulder_mid, hip_mid)
        if torso > 1e-4:
            return torso

    if left_shoulder[2] >= min_conf and right_shoulder[2] >= min_conf:
        width = _dist(left_shoulder, right_shoulder)
        if width > 1e-4:
            return width

    if left_hip[2] >= min_conf and right_hip[2] >= min_conf:
        width = _dist(left_hip, right_hip)
        if width > 1e-4:
            return width

    return 1.0


def stabilize_scale(
    current_scale: float,
    previous_scale: float | None,
    *,
    alpha: float = 0.2,
    min_scale: float = 1e-3,
    max_scale: float = 10.0,
) -> float:
    bounded = max(min_scale, min(max_scale, current_scale))
    if previous_scale is None:
        return bounded
    return alpha * bounded + (1.0 - alpha) * previous_scale

