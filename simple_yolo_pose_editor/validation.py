from __future__ import annotations

from typing import Dict, List


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def validate_frame_shape(frame: Dict[str, object]) -> List[str]:
    errors: List[str] = []
    if "frame_index" not in frame:
        errors.append("Missing field: frame_index")
    shape = frame.get("image_shape_hwc")
    if not isinstance(shape, list) or len(shape) < 2:
        errors.append("Missing or invalid image_shape_hwc")
    return errors


def validate_and_normalize_frame(frame: Dict[str, object]) -> List[str]:
    errors = validate_frame_shape(frame)
    if errors:
        return errors

    shape = frame["image_shape_hwc"]
    height = int(shape[0])
    width = int(shape[1])
    if height <= 0 or width <= 0:
        return ["Invalid image size in image_shape_hwc"]

    keypoints_xy = frame.get("keypoints_xy")
    keypoints_xyn = frame.get("keypoints_xyn")
    keypoints_conf = frame.get("keypoints_conf")
    if not isinstance(keypoints_xy, list) or not keypoints_xy or len(keypoints_xy[0]) != 17:
        errors.append("keypoints_xy[0] must contain 17 joints")
        return errors
    if not isinstance(keypoints_xyn, list) or not keypoints_xyn or len(keypoints_xyn[0]) != 17:
        errors.append("keypoints_xyn[0] must contain 17 joints")
        return errors
    if not isinstance(keypoints_conf, list) or not keypoints_conf or len(keypoints_conf[0]) != 17:
        errors.append("keypoints_conf[0] must contain 17 values")
        return errors

    for i in range(17):
        xy = keypoints_xy[0][i]
        xyn = keypoints_xyn[0][i]
        conf = float(keypoints_conf[0][i])
        if not isinstance(xy, list) or len(xy) != 2:
            errors.append(f"Joint {i} keypoints_xy must have 2 values")
            continue
        if not isinstance(xyn, list) or len(xyn) != 2:
            errors.append(f"Joint {i} keypoints_xyn must have 2 values")
            continue
        x = _clamp(float(xy[0]), 0.0, float(width))
        y = _clamp(float(xy[1]), 0.0, float(height))
        keypoints_xy[0][i] = [x, y]
        keypoints_xyn[0][i] = [_clamp(x / float(width), 0.0, 1.0), _clamp(y / float(height), 0.0, 1.0)]
        keypoints_conf[0][i] = _clamp(conf, 0.0, 1.0)

    return errors

