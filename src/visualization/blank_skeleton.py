from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np

from src.pose2d.schemas import COCO_SKELETON_EDGES, DEFAULT_OMITTED_JOINTS, Keypoint


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("OpenCV (cv2) is required for visualization.") from exc
    return cv2


def render_blank_skeleton(
    frame_shape: Tuple[int, int, int],
    keypoints: Dict[str, Keypoint],
    *,
    confidence_threshold: float = 0.3,
    omitted_joints: Iterable[str] | None = None,
) -> "np.ndarray":
    cv2 = _require_cv2()
    omitted = set(omitted_joints or DEFAULT_OMITTED_JOINTS)
    canvas = np.zeros(frame_shape, dtype=np.uint8)

    for a_name, b_name in COCO_SKELETON_EDGES:
        if a_name in omitted or b_name in omitted:
            continue
        a = keypoints.get(a_name, (0.0, 0.0, 0.0))
        b = keypoints.get(b_name, (0.0, 0.0, 0.0))
        if a[2] < confidence_threshold or b[2] < confidence_threshold:
            continue
        pa = (int(round(a[0] * frame_shape[1])), int(round(a[1] * frame_shape[0])))
        pb = (int(round(b[0] * frame_shape[1])), int(round(b[1] * frame_shape[0])))
        cv2.line(canvas, pa, pb, (0, 255, 255), 2, lineType=cv2.LINE_AA)

    for name, (x, y, conf) in keypoints.items():
        if name in omitted or conf < confidence_threshold:
            continue
        p = (int(round(x * frame_shape[1])), int(round(y * frame_shape[0])))
        cv2.circle(canvas, p, 3, (0, 255, 0), -1, lineType=cv2.LINE_AA)
    return canvas

