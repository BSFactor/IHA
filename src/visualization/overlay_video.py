from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

from src.pose2d.schemas import COCO_SKELETON_EDGES, DEFAULT_OMITTED_JOINTS, Keypoint
from src.video.loader import iter_video_frames, load_video_metadata
from .blank_skeleton import render_blank_skeleton
from .frame_export import export_png_frame


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("OpenCV (cv2) is required for visualization.") from exc
    return cv2


def overlay_pose_on_frame(
    frame: "object",
    keypoints: Dict[str, Keypoint],
    *,
    confidence_threshold: float = 0.3,
    omitted_joints: Iterable[str] | None = None,
) -> "object":
    cv2 = _require_cv2()
    omitted = set(omitted_joints or DEFAULT_OMITTED_JOINTS)
    output = frame.copy()
    h, w = output.shape[:2]

    for a_name, b_name in COCO_SKELETON_EDGES:
        if a_name in omitted or b_name in omitted:
            continue
        a = keypoints.get(a_name, (0.0, 0.0, 0.0))
        b = keypoints.get(b_name, (0.0, 0.0, 0.0))
        if a[2] < confidence_threshold or b[2] < confidence_threshold:
            continue
        pa = (int(round(a[0] * w)), int(round(a[1] * h)))
        pb = (int(round(b[0] * w)), int(round(b[1] * h)))
        cv2.line(output, pa, pb, (0, 255, 255), 2, lineType=cv2.LINE_AA)

    for name, (x, y, conf) in keypoints.items():
        if name in omitted or conf < confidence_threshold:
            continue
        p = (int(round(x * w)), int(round(y * h)))
        cv2.circle(output, p, 3, (0, 255, 0), -1, lineType=cv2.LINE_AA)
    return output


def render_pose_videos(
    *,
    video_path: str | Path,
    raw_frames: List[dict],
    smoothed_frames: List[dict],
    out_dir: str | Path,
    export_png_every: int = 0,
    confidence_threshold: float = 0.3,
) -> dict:
    cv2 = _require_cv2()
    metadata = load_video_metadata(video_path)
    frame_map_raw = {int(f["frame"]): f for f in raw_frames}
    frame_map_smooth = {int(f["frame"]): f for f in smoothed_frames}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    overlay_path = out / "pose2d_overlay_raw.avi"
    blank_path = out / "pose2d_blank_smoothed.avi"
    png_dir = out / "frames_smoothed_blank"

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    overlay_writer = cv2.VideoWriter(str(overlay_path), fourcc, metadata.fps or 30.0, (metadata.width, metadata.height))
    blank_writer = cv2.VideoWriter(str(blank_path), fourcc, metadata.fps or 30.0, (metadata.width, metadata.height))

    exported_pngs = 0
    for frame_index, frame in iter_video_frames(video_path):
        raw = frame_map_raw.get(frame_index)
        smooth = frame_map_smooth.get(frame_index)
        if raw is None and smooth is None:
            continue

        raw_keypoints = {
            k: (float(v[0]), float(v[1]), float(v[2]))
            for k, v in (raw or smooth)["keypoints"].items()
        }
        smooth_keypoints = {
            k: (float(v[0]), float(v[1]), float(v[2]))
            for k, v in (smooth or raw)["keypoints"].items()
        }
        overlay_frame = overlay_pose_on_frame(
            frame,
            raw_keypoints,
            confidence_threshold=confidence_threshold,
        )
        blank_frame = render_blank_skeleton(
            frame.shape,
            smooth_keypoints,
            confidence_threshold=confidence_threshold,
        )
        overlay_writer.write(overlay_frame)
        blank_writer.write(blank_frame)

        if export_png_every > 0 and frame_index % export_png_every == 0:
            export_png_frame(blank_frame, png_dir, frame_index)
            exported_pngs += 1

    overlay_writer.release()
    blank_writer.release()
    return {
        "overlay_video": str(overlay_path),
        "blank_video": str(blank_path),
        "png_frames_exported": exported_pngs,
        "png_dir": str(png_dir),
    }

