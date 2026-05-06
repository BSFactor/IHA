from __future__ import annotations

from typing import Dict

from .schemas import Keypoint, ensure_all_keypoints


def gate_keypoints_by_confidence(
    keypoints: Dict[str, Keypoint],
    *,
    min_confidence: float,
    previous: Dict[str, Keypoint] | None = None,
) -> Dict[str, Keypoint]:
    output: Dict[str, Keypoint] = {}
    complete = ensure_all_keypoints(keypoints)
    for name, (x, y, conf) in complete.items():
        if conf >= min_confidence:
            output[name] = (x, y, conf)
            continue
        if previous and name in previous:
            px, py, _pconf = previous[name]
            output[name] = (px, py, 0.0)
        else:
            output[name] = (x, y, 0.0)
    return output

