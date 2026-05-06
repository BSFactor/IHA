from __future__ import annotations

from typing import Dict, List, Tuple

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


def _midpoint(a: Vec2Conf, b: Vec2Conf) -> Vec2Conf:
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, min(a[2], b[2]))


def _bend_depth(base: Vec2Conf, hinge: Vec2Conf, end: Vec2Conf) -> float:
    ax = base[0] - hinge[0]
    ay = base[1] - hinge[1]
    bx = end[0] - hinge[0]
    by = end[1] - hinge[1]
    a_mag = (ax * ax + ay * ay) ** 0.5
    b_mag = (bx * bx + by * by) ** 0.5
    if a_mag < 1e-6 or b_mag < 1e-6:
        return 0.0
    cos_theta = max(-1.0, min(1.0, (ax * bx + ay * by) / (a_mag * b_mag)))
    return 1.0 - (cos_theta + 1.0) * 0.5


def _to_local(kp: Vec2Conf, pelvis: Vec2Conf, scale: float, z: float = 0.0) -> Vec3:
    safe_scale = max(scale, 1e-4)
    return ((kp[0] - pelvis[0]) / safe_scale, ((pelvis[1] - kp[1]) / safe_scale) + 1.0, z)


def _fallback_head(left_shoulder: Vec2Conf, right_shoulder: Vec2Conf, chest: Vec2Conf) -> Vec2Conf:
    shoulder_width = ((left_shoulder[0] - right_shoulder[0]) ** 2 + (left_shoulder[1] - right_shoulder[1]) ** 2) ** 0.5
    return (chest[0], chest[1] - max(0.02, shoulder_width * 0.6), min(left_shoulder[2], right_shoulder[2]))


def _get_point(name: str, keypoints: Dict[str, Vec2Conf], previous: Dict[str, Vec2Conf] | None) -> Vec2Conf:
    kp = keypoints.get(name, (0.0, 0.0, 0.0))
    if kp[2] > 0.0:
        return kp
    if previous and name in previous:
        px, py, _ = previous[name]
        return (px, py, 0.0)
    return kp


def lift_pose2d_to_canonical_motion(
    pose2d_payload: dict,
    *,
    z_smoothing_alpha: float = 0.35,
) -> dict:
    fps = int(pose2d_payload.get("fps", 30))
    frames_2d = pose2d_payload.get("frames", [])
    if not frames_2d:
        raise RuntimeError("pose2d payload has no frames")

    result_frames: List[dict] = []
    previous_scale: float | None = None
    previous_kp: Dict[str, Vec2Conf] | None = None
    previous_joints: Dict[str, Vec3] = {}

    for frame in frames_2d:
        out_frame = empty_frame(int(frame["frame"]))
        keypoints: Dict[str, Vec2Conf] = {
            name: (float(v[0]), float(v[1]), float(v[2]))
            for name, v in frame["keypoints"].items()
        }

        left_hip = _get_point("left_hip", keypoints, previous_kp)
        right_hip = _get_point("right_hip", keypoints, previous_kp)
        left_shoulder = _get_point("left_shoulder", keypoints, previous_kp)
        right_shoulder = _get_point("right_shoulder", keypoints, previous_kp)
        pelvis = _midpoint(left_hip, right_hip)
        chest = _midpoint(left_shoulder, right_shoulder)
        spine = _midpoint(pelvis, chest)
        head = _get_point("nose", keypoints, previous_kp)
        if head[2] <= 0.0:
            head = _fallback_head(left_shoulder, right_shoulder, chest)
        neck = _midpoint(chest, head)

        scale = stabilize_scale(estimate_scale(keypoints), previous_scale)
        previous_scale = scale

        left_elbow = _get_point("left_elbow", keypoints, previous_kp)
        right_elbow = _get_point("right_elbow", keypoints, previous_kp)
        left_wrist = _get_point("left_wrist", keypoints, previous_kp)
        right_wrist = _get_point("right_wrist", keypoints, previous_kp)
        left_knee = _get_point("left_knee", keypoints, previous_kp)
        right_knee = _get_point("right_knee", keypoints, previous_kp)
        left_ankle = _get_point("left_ankle", keypoints, previous_kp)
        right_ankle = _get_point("right_ankle", keypoints, previous_kp)

        left_arm_bend = _bend_depth(left_shoulder, left_elbow, left_wrist)
        right_arm_bend = _bend_depth(right_shoulder, right_elbow, right_wrist)
        left_leg_bend = _bend_depth(left_hip, left_knee, left_ankle)
        right_leg_bend = _bend_depth(right_hip, right_knee, right_ankle)

        joint_2d = {
            "root": pelvis,
            "pelvis": pelvis,
            "spine": spine,
            "chest": chest,
            "neck": neck,
            "head": head,
            "left_shoulder": left_shoulder,
            "left_elbow": left_elbow,
            "left_wrist": left_wrist,
            "right_shoulder": right_shoulder,
            "right_elbow": right_elbow,
            "right_wrist": right_wrist,
            "left_hip": left_hip,
            "left_knee": left_knee,
            "left_ankle": left_ankle,
            "left_foot": (left_ankle[0], left_ankle[1] + 0.03, left_ankle[2]),
            "right_hip": right_hip,
            "right_knee": right_knee,
            "right_ankle": right_ankle,
            "right_foot": (right_ankle[0], right_ankle[1] + 0.03, right_ankle[2]),
        }
        z_bias = {
            "left_elbow": 0.10 * left_arm_bend,
            "left_wrist": 0.15 * left_arm_bend,
            "right_elbow": -0.10 * right_arm_bend,
            "right_wrist": -0.15 * right_arm_bend,
            "left_knee": 0.06 * left_leg_bend,
            "left_ankle": 0.08 * left_leg_bend,
            "left_foot": 0.08 * left_leg_bend,
            "right_knee": -0.06 * right_leg_bend,
            "right_ankle": -0.08 * right_leg_bend,
            "right_foot": -0.08 * right_leg_bend,
        }

        for joint_name in CANONICAL_JOINTS:
            kp = joint_2d[joint_name]
            if kp[2] <= 0.0:
                prev = previous_joints.get(joint_name)
                if prev is None:
                    out_frame["joints"][joint_name] = {"position": None, "confidence": 0.0}
                else:
                    out_frame["joints"][joint_name] = {
                        "position": [prev[0], prev[1], prev[2]],
                        "confidence": 0.0,
                    }
                continue

            z_value = z_bias.get(joint_name, 0.0)
            if joint_name in previous_joints:
                z_value = z_smoothing_alpha * z_value + (1.0 - z_smoothing_alpha) * previous_joints[joint_name][2]
            pos = _to_local(kp, pelvis, scale, z=z_value)
            previous_joints[joint_name] = pos
            out_frame["joints"][joint_name] = {
                "position": [pos[0], pos[1], pos[2]],
                "confidence": float(kp[2]),
            }

        previous_kp = keypoints
        result_frames.append(out_frame)

    smoothed_frames = smooth_joint_positions(result_frames, alpha=0.35)
    with_contacts = detect_contacts(smoothed_frames)
    return {
        "schema": CANONICAL_SCHEMA_VERSION,
        "fps": fps,
        "coordinate_system": CANONICAL_COORDINATE_SYSTEM,
        "source": {
            "type": "pseudo3d",
            "input": str(pose2d_payload.get("source_path", "pose2d_smoothed.json")),
        },
        "frames": with_contacts,
    }

