from __future__ import annotations

from typing import Dict, List

CANONICAL_JOINTS: List[str] = [
    "root",
    "pelvis",
    "spine",
    "chest",
    "neck",
    "head",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
    "left_hip",
    "left_knee",
    "left_ankle",
    "left_foot",
    "right_hip",
    "right_knee",
    "right_ankle",
    "right_foot",
]

CANONICAL_SKELETON_EDGES: List[tuple[str, str]] = [
    ("root", "pelvis"),
    ("pelvis", "spine"),
    ("spine", "chest"),
    ("chest", "neck"),
    ("neck", "head"),
    ("chest", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("chest", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("pelvis", "left_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_foot"),
    ("pelvis", "right_hip"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_foot"),
]

CANONICAL_COORDINATE_SYSTEM = "canonical_y_up_z_forward"
CANONICAL_SCHEMA_VERSION = "canonical_motion.v1"


def empty_joint_state() -> Dict[str, object]:
    return {"position": None, "confidence": 0.0}


def empty_frame(frame_index: int) -> Dict[str, object]:
    return {
        "frame": int(frame_index),
        "joints": {name: empty_joint_state() for name in CANONICAL_JOINTS},
        "contacts": {"left_foot": False, "right_foot": False},
    }
