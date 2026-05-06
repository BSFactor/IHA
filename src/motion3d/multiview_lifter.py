from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from src.pose2d.confidence_filter import gate_keypoints_by_confidence
from src.pose2d.person_selector import select_main_person
from src.pose2d.schemas import COCO_KEYPOINT_NAMES, pose_frame
from src.pose2d.smoother import smooth_pose2d_frames
from src.video.loader import iter_video_frames, load_video_metadata

from .canonical_schema import (
    CANONICAL_COORDINATE_SYSTEM,
    CANONICAL_JOINTS,
    CANONICAL_SCHEMA_VERSION,
    empty_frame,
)
from .contact_detector import detect_contacts
from .scale_normalizer import estimate_scale, stabilize_scale
from .temporal_filter import smooth_joint_positions

Vec2Conf = Tuple[float, float, float]
Vec3 = Tuple[float, float, float]


@dataclass
class SparsePoseSequence:
    fps: float
    frames: List[dict]


def _midpoint(a: Vec2Conf, b: Vec2Conf) -> Vec2Conf:
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, min(a[2], b[2]))


def _fallback_head(left_shoulder: Vec2Conf, right_shoulder: Vec2Conf, chest: Vec2Conf) -> Vec2Conf:
    shoulder_width = ((left_shoulder[0] - right_shoulder[0]) ** 2 + (left_shoulder[1] - right_shoulder[1]) ** 2) ** 0.5
    return (chest[0], chest[1] - max(0.02, shoulder_width * 0.6), min(left_shoulder[2], right_shoulder[2]))


def _fuse_pair(a: Vec2Conf, b: Vec2Conf) -> Vec2Conf:
    if a[2] <= 0.0 and b[2] <= 0.0:
        return (a[0], a[1], 0.0)
    if a[2] <= 0.0:
        return b
    if b[2] <= 0.0:
        return a
    total = a[2] + b[2]
    if total <= 1e-6:
        return a if a[2] >= b[2] else b
    return (
        ((a[0] * a[2]) + (b[0] * b[2])) / total,
        ((a[1] * a[2]) + (b[1] * b[2])) / total,
        max(a[2], b[2]),
    )


def _complete_keypoints(keypoints: Dict[str, Vec2Conf]) -> Dict[str, Vec2Conf]:
    out = dict(keypoints)
    for name in COCO_KEYPOINT_NAMES:
        out.setdefault(name, (0.0, 0.0, 0.0))
    return out


def _derive_view_joints(keypoints: Dict[str, Vec2Conf]) -> Dict[str, Vec2Conf]:
    left_hip = keypoints["left_hip"]
    right_hip = keypoints["right_hip"]
    left_shoulder = keypoints["left_shoulder"]
    right_shoulder = keypoints["right_shoulder"]
    pelvis = _midpoint(left_hip, right_hip)
    chest = _midpoint(left_shoulder, right_shoulder)
    spine = _midpoint(pelvis, chest)
    head = keypoints["nose"]
    if head[2] <= 0.0:
        head = _fallback_head(left_shoulder, right_shoulder, chest)
    neck = _midpoint(chest, head)
    return {
        "root": pelvis,
        "pelvis": pelvis,
        "spine": spine,
        "chest": chest,
        "neck": neck,
        "head": head,
        "left_shoulder": left_shoulder,
        "left_elbow": keypoints["left_elbow"],
        "left_wrist": keypoints["left_wrist"],
        "right_shoulder": right_shoulder,
        "right_elbow": keypoints["right_elbow"],
        "right_wrist": keypoints["right_wrist"],
        "left_hip": left_hip,
        "left_knee": keypoints["left_knee"],
        "left_ankle": keypoints["left_ankle"],
        "left_foot": (keypoints["left_ankle"][0], keypoints["left_ankle"][1] + 0.03, keypoints["left_ankle"][2]),
        "right_hip": right_hip,
        "right_knee": keypoints["right_knee"],
        "right_ankle": keypoints["right_ankle"],
        "right_foot": (keypoints["right_ankle"][0], keypoints["right_ankle"][1] + 0.03, keypoints["right_ankle"][2]),
    }


def _choose_frame(frame_list: List[dict], index: int) -> dict:
    if index < len(frame_list):
        return frame_list[index]
    return frame_list[-1]


def _mean_conf(*values: Vec2Conf) -> float:
    valid = [v[2] for v in values if v[2] > 0.0]
    if not valid:
        return 0.0
    return float(sum(valid) / len(valid))


def extract_sparse_pose_sequence(
    *,
    video_path: str | Path,
    detector: "object",
    stride: int,
    min_confidence: float,
    smooth_alpha: float,
) -> SparsePoseSequence:
    metadata = load_video_metadata(video_path)
    raw_frames: List[dict] = []
    previous_keypoints: Dict[str, Vec2Conf] | None = None
    sampled_index = 0

    for _frame_index, frame in iter_video_frames(video_path, stride=stride):
        detections = detector.detect(frame)
        main_person = select_main_person(detections)
        if main_person is None:
            continue
        gated = gate_keypoints_by_confidence(
            main_person.keypoints,
            min_confidence=min_confidence,
            previous=previous_keypoints,
        )
        previous_keypoints = gated
        for name in COCO_KEYPOINT_NAMES:
            gated.setdefault(name, (0.0, 0.0, 0.0))
        raw_frames.append(pose_frame(sampled_index, gated))
        sampled_index += 1

    smoothed_frames = smooth_pose2d_frames(raw_frames, base_alpha=smooth_alpha) if raw_frames else []
    sampled_fps = float(metadata.fps) / float(stride) if metadata.fps > 0 else 0.0
    return SparsePoseSequence(fps=sampled_fps, frames=smoothed_frames)


def fuse_multiview_pose_frames(
    front_a_frames: Iterable[dict],
    front_b_frames: Iterable[dict],
    side_a_frames: Iterable[dict],
    side_b_frames: Iterable[dict],
    *,
    fps: float,
    z_smoothing_alpha: float = 0.35,
) -> dict:
    front_a = list(front_a_frames)
    front_b = list(front_b_frames)
    side_a = list(side_a_frames)
    side_b = list(side_b_frames)
    frame_count = min(len(front_a), len(front_b), len(side_a), len(side_b))
    if frame_count == 0:
        raise RuntimeError("No overlapping sparse frames available for multiview fusion")

    result_frames: List[dict] = []
    previous_scale: float | None = None
    previous_positions: Dict[str, Vec3] = {}

    for idx in range(frame_count):
        frame_front_a = _complete_keypoints({k: (float(v[0]), float(v[1]), float(v[2])) for k, v in _choose_frame(front_a, idx)["keypoints"].items()})
        frame_front_b = _complete_keypoints({k: (float(v[0]), float(v[1]), float(v[2])) for k, v in _choose_frame(front_b, idx)["keypoints"].items()})
        frame_side_a = _complete_keypoints({k: (float(v[0]), float(v[1]), float(v[2])) for k, v in _choose_frame(side_a, idx)["keypoints"].items()})
        frame_side_b = _complete_keypoints({k: (float(v[0]), float(v[1]), float(v[2])) for k, v in _choose_frame(side_b, idx)["keypoints"].items()})

        fused_front = {name: _fuse_pair(frame_front_a[name], frame_front_b[name]) for name in COCO_KEYPOINT_NAMES}
        fused_side = {name: _fuse_pair(frame_side_a[name], frame_side_b[name]) for name in COCO_KEYPOINT_NAMES}

        front_view = _derive_view_joints(fused_front)
        side_view = _derive_view_joints(fused_side)

        front_scale = estimate_scale(fused_front)
        side_scale = estimate_scale(fused_side)
        shared_scale = stabilize_scale((front_scale + side_scale) * 0.5, previous_scale)
        previous_scale = shared_scale

        front_pelvis = front_view["pelvis"]
        side_pelvis = side_view["pelvis"]
        front_safe = max(front_scale, 1e-4)
        side_safe = max(side_scale, 1e-4)

        out_frame = empty_frame(idx)
        for joint_name in CANONICAL_JOINTS:
            front_joint = front_view[joint_name]
            side_joint = side_view[joint_name]

            conf = _mean_conf(front_joint, side_joint)
            if conf <= 0.0:
                prev = previous_positions.get(joint_name)
                if prev is not None:
                    out_frame["joints"][joint_name] = {"position": [prev[0], prev[1], prev[2]], "confidence": 0.0}
                else:
                    out_frame["joints"][joint_name] = {"position": None, "confidence": 0.0}
                continue

            x_value = (front_joint[0] - front_pelvis[0]) / front_safe
            front_y = (front_pelvis[1] - front_joint[1]) / front_safe
            side_y = (side_pelvis[1] - side_joint[1]) / side_safe

            y_weights = []
            if front_joint[2] > 0.0:
                y_weights.append((front_y, front_joint[2]))
            if side_joint[2] > 0.0:
                y_weights.append((side_y, side_joint[2]))
            if y_weights:
                weight_total = sum(weight for _value, weight in y_weights)
                y_value = sum(value * weight for value, weight in y_weights) / max(weight_total, 1e-6)
            else:
                y_value = 0.0
            y_value += 1.0

            z_value = (side_joint[0] - side_pelvis[0]) / side_safe
            prev = previous_positions.get(joint_name)
            if prev is not None:
                z_value = (z_smoothing_alpha * z_value) + ((1.0 - z_smoothing_alpha) * prev[2])

            position = (x_value, y_value, z_value)
            previous_positions[joint_name] = position
            out_frame["joints"][joint_name] = {
                "position": [position[0], position[1], position[2]],
                "confidence": conf,
            }

        result_frames.append(out_frame)

    smoothed = smooth_joint_positions(result_frames, alpha=0.35)
    with_contacts = detect_contacts(smoothed)
    return {
        "schema": CANONICAL_SCHEMA_VERSION,
        "fps": float(fps),
        "coordinate_system": CANONICAL_COORDINATE_SYSTEM,
        "source": {
            "type": "multiview_simple",
            "input": "front_a,front_b,side_a,side_b",
        },
        "frames": with_contacts,
    }


def write_sparse_pose_payload(path: str | Path, sequence: SparsePoseSequence) -> None:
    from src.utils.json_io import write_json

    write_json(
        path,
        {
            "schema": "pose2d.v2",
            "fps": sequence.fps,
            "frames": sequence.frames,
        },
    )
