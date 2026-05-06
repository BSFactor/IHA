from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

BoundingBox = Tuple[float, float, float, float]
Keypoint = Tuple[float, float, float]

COCO_KEYPOINT_NAMES: List[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

COCO_KEYPOINT_INDEX = {name: idx for idx, name in enumerate(COCO_KEYPOINT_NAMES)}

# Centralized skeleton definition used by all visualizers.
COCO_SKELETON_EDGES: List[Tuple[str, str]] = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

DEFAULT_OMITTED_JOINTS = {"left_eye", "right_eye", "left_ear", "right_ear"}


@dataclass
class PersonPose:
    keypoints: Dict[str, Keypoint]
    bbox: BoundingBox

    @property
    def area(self) -> float:
        min_x, min_y, max_x, max_y = self.bbox
        return max(0.0, max_x - min_x) * max(0.0, max_y - min_y)

    @property
    def average_confidence(self) -> float:
        if not self.keypoints:
            return 0.0
        return sum(kp[2] for kp in self.keypoints.values()) / len(self.keypoints)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def as_keypoint_dict(
    keypoints_xy: "object",
    keypoints_conf: "object",
    width: int,
    height: int,
) -> Dict[str, Keypoint]:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be > 0")
    points: Dict[str, Keypoint] = {}
    for idx, name in enumerate(COCO_KEYPOINT_NAMES):
        x = float(keypoints_xy[idx][0]) / float(width)
        y = float(keypoints_xy[idx][1]) / float(height)
        conf = float(keypoints_conf[idx])
        points[name] = (clamp01(x), clamp01(y), clamp01(conf))
    return points


def ensure_all_keypoints(keypoints: Dict[str, Keypoint]) -> Dict[str, Keypoint]:
    complete = dict(keypoints)
    for name in COCO_KEYPOINT_NAMES:
        complete.setdefault(name, (0.0, 0.0, 0.0))
    return complete


def compute_bbox(keypoints: Dict[str, Keypoint], min_conf: float = 0.05) -> BoundingBox:
    xs = [kp[0] for kp in keypoints.values() if kp[2] >= min_conf]
    ys = [kp[1] for kp in keypoints.values() if kp[2] >= min_conf]
    if not xs or not ys:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), min(ys), max(xs), max(ys))


def pose_frame(frame_index: int, keypoints: Dict[str, Keypoint]) -> dict:
    return {
        "frame": int(frame_index),
        "keypoints": {name: [kp[0], kp[1], kp[2]] for name, kp in keypoints.items()},
    }


