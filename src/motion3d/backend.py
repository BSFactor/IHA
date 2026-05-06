from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from src.pose2d.yolo_detector import YoloPoseDetector
from src.utils.json_io import read_json, write_json

from .multiview_lifter import (
    extract_sparse_pose_sequence,
    fuse_multiview_pose_frames,
    write_sparse_pose_payload,
)
from .pseudo_lifter import lift_pose2d_to_canonical_motion


@dataclass
class Motion3DBackend:
    name: str

    def reconstruct(self, input_path: str, output_path: str, **kwargs: Any) -> Dict[str, Any]:
        raise NotImplementedError


class Pseudo3DBackend(Motion3DBackend):
    def __init__(self) -> None:
        super().__init__(name="pseudo3d")

    def reconstruct(self, input_path: str, output_path: str, **kwargs: Any) -> Dict[str, Any]:
        pose2d_payload = read_json(input_path)
        pose2d_payload["source_path"] = input_path
        motion = lift_pose2d_to_canonical_motion(pose2d_payload, **kwargs)
        write_json(output_path, motion)
        return {"ok": True, "backend": self.name, "output_path": output_path, "frame_count": len(motion["frames"])}


class MultiViewSimpleBackend(Motion3DBackend):
    def __init__(self) -> None:
        super().__init__(name="multiview_simple")

    def reconstruct(self, input_path: str, output_path: str, **kwargs: Any) -> Dict[str, Any]:
        required = ["front_a_path", "front_b_path", "side_a_path", "side_b_path", "model_name", "stride", "out_dir"]
        missing = [name for name in required if name not in kwargs]
        if missing:
            raise ValueError(f"Missing kwargs for multiview reconstruction: {', '.join(missing)}")

        detector = YoloPoseDetector(
            model_name=str(kwargs["model_name"]),
            conf_threshold=float(kwargs.get("conf_threshold", 0.25)),
            device=kwargs.get("device"),
        )
        stride = int(kwargs["stride"])
        min_confidence = float(kwargs.get("min_confidence", 0.3))
        smooth_alpha = float(kwargs.get("smooth_alpha", 0.5))
        out_dir = kwargs["out_dir"]

        front_a = extract_sparse_pose_sequence(
            video_path=kwargs["front_a_path"],
            detector=detector,
            stride=stride,
            min_confidence=min_confidence,
            smooth_alpha=smooth_alpha,
        )
        front_b = extract_sparse_pose_sequence(
            video_path=kwargs["front_b_path"],
            detector=detector,
            stride=stride,
            min_confidence=min_confidence,
            smooth_alpha=smooth_alpha,
        )
        side_a = extract_sparse_pose_sequence(
            video_path=kwargs["side_a_path"],
            detector=detector,
            stride=stride,
            min_confidence=min_confidence,
            smooth_alpha=smooth_alpha,
        )
        side_b = extract_sparse_pose_sequence(
            video_path=kwargs["side_b_path"],
            detector=detector,
            stride=stride,
            min_confidence=min_confidence,
            smooth_alpha=smooth_alpha,
        )

        write_sparse_pose_payload(f"{out_dir}/pose2d_front_a.json", front_a)
        write_sparse_pose_payload(f"{out_dir}/pose2d_front_b.json", front_b)
        write_sparse_pose_payload(f"{out_dir}/pose2d_side_a.json", side_a)
        write_sparse_pose_payload(f"{out_dir}/pose2d_side_b.json", side_b)

        fused_fps = min(front_a.fps, front_b.fps, side_a.fps, side_b.fps)
        motion = fuse_multiview_pose_frames(
            front_a.frames,
            front_b.frames,
            side_a.frames,
            side_b.frames,
            fps=fused_fps if fused_fps > 0 else 10.0,
        )
        motion["source"] = {
            "type": self.name,
            "front_a": str(kwargs["front_a_path"]),
            "front_b": str(kwargs["front_b_path"]),
            "side_a": str(kwargs["side_a_path"]),
            "side_b": str(kwargs["side_b_path"]),
            "stride": stride,
            "model": str(kwargs["model_name"]),
        }
        write_json(output_path, motion)
        return {"ok": True, "backend": self.name, "output_path": output_path, "frame_count": len(motion["frames"])}
