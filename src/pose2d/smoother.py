from __future__ import annotations

from typing import Dict, Iterable, List

from .schemas import COCO_KEYPOINT_NAMES, Keypoint

DEFAULT_ALPHA = 0.5
JOINT_ALPHA_OVERRIDES = {
    "left_knee": 0.35,
    "right_knee": 0.35,
    "left_ankle": 0.25,
    "right_ankle": 0.25,
}


def smooth_keypoints(
    keypoints: Dict[str, Keypoint],
    previous: Dict[str, Keypoint] | None,
    *,
    base_alpha: float = DEFAULT_ALPHA,
    joint_alpha_overrides: Dict[str, float] | None = None,
) -> Dict[str, Keypoint]:
    if not 0.0 < base_alpha <= 1.0:
        raise ValueError("base_alpha must be in (0, 1]")
    if previous is None:
        return dict(keypoints)

    output: Dict[str, Keypoint] = {}
    overrides = joint_alpha_overrides or JOINT_ALPHA_OVERRIDES
    for name in COCO_KEYPOINT_NAMES:
        x, y, conf = keypoints[name]
        px, py, _pconf = previous[name]
        alpha = overrides.get(name, base_alpha)
        if conf <= 0.0:
            output[name] = (px, py, 0.0)
        else:
            output[name] = (
                alpha * x + (1.0 - alpha) * px,
                alpha * y + (1.0 - alpha) * py,
                conf,
            )
    return output


def smooth_pose2d_frames(
    frames: Iterable[dict],
    *,
    base_alpha: float = DEFAULT_ALPHA,
) -> List[dict]:
    smoothed: List[dict] = []
    previous: Dict[str, Keypoint] | None = None

    for frame in frames:
        keypoints = {
            name: (float(v[0]), float(v[1]), float(v[2]))
            for name, v in frame["keypoints"].items()
        }
        current = smooth_keypoints(keypoints, previous, base_alpha=base_alpha)
        smoothed.append(
            {
                "frame": int(frame["frame"]),
                "keypoints": {name: [kp[0], kp[1], kp[2]] for name, kp in current.items()},
            }
        )
        previous = current
    return smoothed

