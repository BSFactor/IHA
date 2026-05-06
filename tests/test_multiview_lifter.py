from __future__ import annotations

import math
import unittest

from src.motion3d.backend import MultiViewSimpleBackend
from src.motion3d.multiview_lifter import fuse_multiview_pose_frames
from src.pose2d.schemas import COCO_KEYPOINT_NAMES


def _frame(frame_index, keypoints):
    return {"frame": frame_index, "keypoints": keypoints}


def _project_front(point, pelvis_front, scale):
    x, y, _z = point
    return [pelvis_front[0] + (scale * x), pelvis_front[1] - (scale * (y - 1.0)), 0.99]


def _project_side(point, pelvis_side, scale):
    _x, y, z = point
    return [pelvis_side[0] + (scale * z), pelvis_side[1] - (scale * (y - 1.0)), 0.99]


def _reproject_front(position, pelvis_front, scale):
    x, y, _z = position
    return [pelvis_front[0] + (scale * x), pelvis_front[1] - (scale * (y - 1.0))]


def _reproject_side(position, pelvis_side, scale):
    _x, y, z = position
    return [pelvis_side[0] + (scale * z), pelvis_side[1] - (scale * (y - 1.0))]


def _build_sequence():
    return [
        {
            "nose": (0.00, 2.55, 0.02),
            "left_shoulder": (0.32, 2.00, 0.08),
            "right_shoulder": (-0.32, 2.00, -0.08),
            "left_elbow": (0.52, 1.72, 0.18),
            "right_elbow": (-0.46, 1.75, -0.15),
            "left_wrist": (0.70, 1.44, 0.28),
            "right_wrist": (-0.58, 1.48, -0.24),
            "left_hip": (0.20, 1.00, 0.06),
            "right_hip": (-0.20, 1.00, -0.06),
            "left_knee": (0.24, 0.35, 0.14),
            "right_knee": (-0.22, 0.38, -0.14),
            "left_ankle": (0.26, -0.25, 0.20),
            "right_ankle": (-0.24, -0.22, -0.20),
        },
        {
            "nose": (0.01, 2.57, 0.04),
            "left_shoulder": (0.31, 2.02, 0.10),
            "right_shoulder": (-0.31, 2.01, -0.10),
            "left_elbow": (0.50, 1.69, 0.22),
            "right_elbow": (-0.42, 1.73, -0.12),
            "left_wrist": (0.76, 1.38, 0.38),
            "right_wrist": (-0.52, 1.52, -0.21),
            "left_hip": (0.20, 1.00, 0.07),
            "right_hip": (-0.20, 1.00, -0.07),
            "left_knee": (0.26, 0.28, 0.20),
            "right_knee": (-0.20, 0.40, -0.10),
            "left_ankle": (0.29, -0.34, 0.28),
            "right_ankle": (-0.22, -0.18, -0.18),
        },
        {
            "nose": (-0.01, 2.53, 0.01),
            "left_shoulder": (0.33, 1.98, 0.05),
            "right_shoulder": (-0.33, 1.99, -0.09),
            "left_elbow": (0.46, 1.66, 0.14),
            "right_elbow": (-0.50, 1.71, -0.19),
            "left_wrist": (0.60, 1.34, 0.16),
            "right_wrist": (-0.67, 1.40, -0.33),
            "left_hip": (0.19, 1.00, 0.05),
            "right_hip": (-0.19, 1.00, -0.08),
            "left_knee": (0.22, 0.30, 0.11),
            "right_knee": (-0.26, 0.33, -0.18),
            "left_ankle": (0.25, -0.29, 0.16),
            "right_ankle": (-0.30, -0.30, -0.29),
        },
    ]


def _sequence_to_views(sequence, pelvis_front, pelvis_side, scale_front, scale_side):
    front_frames = []
    side_frames = []
    for frame_index, joints in enumerate(sequence):
        front = {name: _project_front(point, pelvis_front, scale_front) for name, point in joints.items()}
        side = {name: _project_side(point, pelvis_side, scale_side) for name, point in joints.items()}
        front_frames.append(_frame(frame_index, front))
        side_frames.append(_frame(frame_index, side))
    return front_frames, side_frames


def _canonical_name_for_keypoint(name):
    if name == "nose":
        return "head"
    return name


def _mean_reprojection_error(payload, gt_front_frames, gt_side_frames, pelvis_front, pelvis_side, scale_front, scale_side):
    front_errors = []
    side_errors = []

    for frame_index, frame in enumerate(payload["frames"]):
        reconstructed = frame["joints"]
        gt_front = gt_front_frames[frame_index]["keypoints"]
        gt_side = gt_side_frames[frame_index]["keypoints"]

        for keypoint_name in COCO_KEYPOINT_NAMES:
            canonical_name = _canonical_name_for_keypoint(keypoint_name)
            state = reconstructed.get(canonical_name, {})
            position = state.get("position")
            if position is None:
                continue

            front_pred = _reproject_front(position, pelvis_front, scale_front)
            side_pred = _reproject_side(position, pelvis_side, scale_side)
            front_gt = gt_front[keypoint_name]
            side_gt = gt_side[keypoint_name]

            front_errors.append(
                math.sqrt(((front_pred[0] - front_gt[0]) ** 2) + ((front_pred[1] - front_gt[1]) ** 2))
            )
            side_errors.append(
                math.sqrt(((side_pred[0] - side_gt[0]) ** 2) + ((side_pred[1] - side_gt[1]) ** 2))
            )

    front_mean = sum(front_errors) / len(front_errors)
    side_mean = sum(side_errors) / len(side_errors)
    combined_mean = (sum(front_errors) + sum(side_errors)) / (len(front_errors) + len(side_errors))
    return {
        "front_mean": front_mean,
        "side_mean": side_mean,
        "combined_mean": combined_mean,
        "samples_per_view": len(front_errors),
    }


class MultiViewLifterTests(unittest.TestCase):
    def test_multiview_backend_class_exposes_expected_name(self):
        backend = MultiViewSimpleBackend()
        self.assertEqual(backend.name, "multiview_simple")

    def test_fuse_multiview_pose_frames_reports_low_mean_reprojection_error(self):
        scale_front = 0.20
        scale_side = 0.18
        pelvis_front = (0.50, 0.62)
        pelvis_side = (0.48, 0.61)

        canonical_sequence = _build_sequence()
        front, side = _sequence_to_views(
            canonical_sequence,
            pelvis_front=pelvis_front,
            pelvis_side=pelvis_side,
            scale_front=scale_front,
            scale_side=scale_side,
        )

        payload = fuse_multiview_pose_frames(
            front,
            front,
            side,
            side,
            fps=30,
            z_smoothing_alpha=1.0,
        )

        self.assertEqual(payload["fps"], 30.0)
        scores = _mean_reprojection_error(
            payload,
            gt_front_frames=front,
            gt_side_frames=side,
            pelvis_front=pelvis_front,
            pelvis_side=pelvis_side,
            scale_front=scale_front,
            scale_side=scale_side,
        )

        expected_samples = len(canonical_sequence) * len(front[0]["keypoints"])
        self.assertEqual(scores["samples_per_view"], expected_samples)
        self.assertLessEqual(scores["front_mean"], 0.01)
        self.assertLessEqual(scores["side_mean"], 0.01)
        self.assertLessEqual(scores["combined_mean"], 0.01)

    def test_fuse_multiview_pose_frames_uses_second_view_when_first_is_occluded(self):
        scale_front = 0.20
        scale_side = 0.18
        pelvis_front = (0.50, 0.62)
        pelvis_side = (0.48, 0.61)

        left_wrist_gt = (0.70, 1.44, 0.28)
        canonical = {
            "nose": (0.00, 2.55, 0.02),
            "left_shoulder": (0.32, 2.00, 0.08),
            "right_shoulder": (-0.32, 2.00, -0.08),
            "left_elbow": (0.52, 1.72, 0.18),
            "right_elbow": (-0.46, 1.75, -0.15),
            "left_wrist": left_wrist_gt,
            "right_wrist": (-0.58, 1.48, -0.24),
            "left_hip": (0.20, 1.00, 0.06),
            "right_hip": (-0.20, 1.00, -0.06),
            "left_knee": (0.24, 0.35, 0.14),
            "right_knee": (-0.22, 0.38, -0.14),
            "left_ankle": (0.26, -0.25, 0.20),
            "right_ankle": (-0.24, -0.22, -0.20),
        }

        front_good = {name: _project_front(point, pelvis_front, scale_front) for name, point in canonical.items()}
        front_bad = {name: value[:] for name, value in front_good.items()}
        front_bad["left_wrist"] = [0.12, 0.90, 0.0]

        side_good = {name: _project_side(point, pelvis_side, scale_side) for name, point in canonical.items()}
        side_bad = {name: value[:] for name, value in side_good.items()}
        side_bad["left_wrist"] = [0.10, 0.85, 0.0]

        payload = fuse_multiview_pose_frames(
            [_frame(0, front_bad)],
            [_frame(0, front_good)],
            [_frame(0, side_bad)],
            [_frame(0, side_good)],
            fps=30,
            z_smoothing_alpha=1.0,
        )

        actual = payload["frames"][0]["joints"]["left_wrist"]["position"]
        self.assertIsNotNone(actual)
        error = math.sqrt(
            ((actual[0] - left_wrist_gt[0]) ** 2)
            + ((actual[1] - left_wrist_gt[1]) ** 2)
            + ((actual[2] - left_wrist_gt[2]) ** 2)
        )
        self.assertLessEqual(error, 1e-6)


if __name__ == "__main__":
    unittest.main()
