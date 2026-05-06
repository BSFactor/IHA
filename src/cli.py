from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path
from typing import Any, Dict, List

from src.motion3d.backend import MultiViewSimpleBackend, Pseudo3DBackend
from src.motion3d.validator import validate_canonical_motion
from src.pose2d.confidence_filter import gate_keypoints_by_confidence
from src.pose2d.person_selector import select_main_person
from src.pose2d.schemas import COCO_KEYPOINT_NAMES, pose_frame
from src.pose2d.smoother import smooth_pose2d_frames
from src.pose2d.yolo_detector import PoseDetector, YoloPoseDetector
from src.utils.json_io import read_json, write_json
from src.utils.logging import configure_logging, get_logger
from src.utils.paths import configs_dir, load_simple_yaml, resolve_model_path
from src.video.loader import iter_video_frames, load_video_metadata
from src.visualization.motion_plotter import write_interactive_3d_plot_html
from src.visualization.overlay_video import render_pose_videos

logger = get_logger("IHA.CLI")


def _load_config() -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "yolo": {"model": "yolo11n-pose.pt", "confidence_threshold": 0.25, "device": ""},
        "smoothing": {"pose2d_alpha": 0.5},
        "visualization": {"confidence_threshold": 0.3, "export_png_every": 0},
    }
    for name in ("default.yaml", "yolo.yaml", "smoothing.yaml"):
        path = configs_dir() / name
        if path.exists():
            payload = load_simple_yaml(path)
            for key, value in payload.items():
                if isinstance(value, dict) and isinstance(defaults.get(key), dict):
                    defaults[key].update(value)
                else:
                    defaults[key] = value
    return defaults


def build_detector(backend: str, *, model_name: str, conf_threshold: float, device: str | None) -> PoseDetector:
    if backend.lower() == "yolo":
        return YoloPoseDetector(
            model_name=resolve_model_path(model_name),
            conf_threshold=conf_threshold,
            device=(device or None),
        )
    raise ValueError(f"Unsupported backend: {backend}")


def run_extract(args: argparse.Namespace) -> int:
    cfg = _load_config()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = load_video_metadata(args.video)
    fps = int(round(metadata.fps)) if metadata.fps > 0 else int(args.fps)

    detector = build_detector(
        args.backend,
        model_name=args.model or cfg["yolo"]["model"],
        conf_threshold=float(args.conf_threshold or cfg["yolo"]["confidence_threshold"]),
        device=args.device or str(cfg["yolo"].get("device", "")),
    )

    raw_frames: List[dict] = []
    previous_keypoints: Dict[str, tuple[float, float, float]] | None = None
    min_conf = float(args.min_confidence)

    for frame_index, frame in iter_video_frames(args.video, max_frames=args.max_frames, stride=args.stride):
        detections = detector.detect(frame)
        main_person = select_main_person(detections)
        if main_person is None:
            continue

        gated = gate_keypoints_by_confidence(
            main_person.keypoints,
            min_confidence=min_conf,
            previous=previous_keypoints,
        )
        previous_keypoints = gated
        for name in COCO_KEYPOINT_NAMES:
            gated.setdefault(name, (0.0, 0.0, 0.0))
        raw_frames.append(pose_frame(frame_index, gated))

    if not raw_frames:
        raise RuntimeError("No person pose frames were detected.")

    smoothed_frames = smooth_pose2d_frames(
        raw_frames,
        base_alpha=float(args.smooth_alpha if args.smooth_alpha is not None else cfg["smoothing"]["pose2d_alpha"]),
    )

    raw_path = out_dir / "pose2d_raw.json"
    smoothed_path = out_dir / "pose2d_smoothed.json"
    legacy_path = out_dir / "pose2d.json"
    write_json(raw_path, {"schema": "pose2d.v2", "fps": fps, "frames": raw_frames})
    write_json(smoothed_path, {"schema": "pose2d.v2", "fps": fps, "frames": smoothed_frames})
    write_json(legacy_path, {"schema": "pose2d.v2", "fps": fps, "frames": smoothed_frames})
    logger.info("Wrote raw 2D pose: %s", raw_path)
    logger.info("Wrote smoothed 2D pose: %s", smoothed_path)

    if not args.skip_visualization:
        vis = render_pose_videos(
            video_path=args.video,
            raw_frames=raw_frames,
            smoothed_frames=smoothed_frames,
            out_dir=out_dir,
            export_png_every=int(args.export_png_every if args.export_png_every is not None else cfg["visualization"]["export_png_every"]),
            confidence_threshold=float(cfg["visualization"]["confidence_threshold"]),
        )
        logger.info("Wrote overlay video: %s", vis["overlay_video"])
        logger.info("Wrote blank skeleton video: %s", vis["blank_video"])
    return 0


def run_lift_3d(args: argparse.Namespace) -> int:
    backend = Pseudo3DBackend()
    result = backend.reconstruct(args.pose2d, args.out)
    logger.info("Lifted canonical motion frames: %s", result["frame_count"])
    logger.info("Wrote canonical motion: %s", args.out)
    return 0


def run_lift_3d_multiview(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "canonical_motion.json"
    backend = MultiViewSimpleBackend()
    result = backend.reconstruct(
        "",
        str(output_path),
        front_a_path=args.front_a,
        front_b_path=args.front_b,
        side_a_path=args.side_a,
        side_b_path=args.side_b,
        model_name=resolve_model_path(args.model),
        stride=int(args.stride),
        out_dir=str(out_dir),
        conf_threshold=float(args.conf_threshold if args.conf_threshold is not None else _load_config()["yolo"]["confidence_threshold"]),
        min_confidence=float(args.min_confidence),
        smooth_alpha=float(args.smooth_alpha if args.smooth_alpha is not None else _load_config()["smoothing"]["pose2d_alpha"]),
        device=args.device,
    )
    logger.info("Lifted multiview canonical motion frames: %s", result["frame_count"])
    logger.info("Wrote canonical motion: %s", output_path)
    return 0


def run_validate_motion(args: argparse.Namespace) -> int:
    payload = read_json(args.motion)
    report = validate_canonical_motion(payload)

    status = "PASS" if report["ok"] else "FAIL"
    print(f"Validation: {status}")
    print(f"Frames: {report['frame_count']}")
    print(f"Warnings: {len(report['warnings'])}")
    print(f"Errors: {len(report['errors'])}")
    print("Missing joint counts:")
    for joint, count in report["missing_joint_counts"].items():
        if count > 0:
            print(f"  {joint}: {count}")
    print("Worst jump frames:")
    for frame_idx, jump in report["worst_jump_frames"]:
        print(f"  frame {frame_idx}: {jump:.4f}")
    print("Scale summary:")
    print(f"  min={report['scale_summary']['min']}")
    print(f"  max={report['scale_summary']['max']}")
    print(f"  mean={report['scale_summary']['mean']}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    for err in report["errors"]:
        print(f"ERROR: {err}")
    return 0 if report["ok"] else 1


def run_plot_3d(args: argparse.Namespace) -> int:
    motion = read_json(args.motion)
    trace_joints = [joint.strip() for joint in str(args.trace_joints).split(",") if joint.strip()]
    out_path = write_interactive_3d_plot_html(
        motion,
        args.out,
        trace_joints=trace_joints,
        fps_override=float(args.fps) if args.fps is not None else None,
        min_confidence=float(args.min_confidence),
    )
    logger.info("Wrote interactive 3D plot HTML: %s", out_path)
    if bool(args.open_browser):
        webbrowser.open(out_path.resolve().as_uri())
        logger.info("Opened interactive plot in browser.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="IHA")
    parser.add_argument("--log-level", default="INFO")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="Extract raw and smoothed 2D pose from video.")
    extract.add_argument("--video", required=True)
    extract.add_argument("--out", required=True)
    extract.add_argument("--backend", default="yolo")
    extract.add_argument("--model", default=None)
    extract.add_argument("--fps", type=int, default=30)
    extract.add_argument("--max-frames", type=int, default=None)
    extract.add_argument("--stride", type=int, default=1)
    extract.add_argument("--conf-threshold", type=float, default=None)
    extract.add_argument("--min-confidence", type=float, default=0.3)
    extract.add_argument("--smooth-alpha", type=float, default=None)
    extract.add_argument("--device", default=None)
    extract.add_argument("--skip-visualization", action="store_true")
    extract.add_argument("--export-png-every", type=int, default=None)
    extract.set_defaults(func=run_extract)

    lift = subparsers.add_parser("lift-3d", help="Lift smoothed 2D pose to canonical 3D motion.")
    lift.add_argument("--pose2d", required=True)
    lift.add_argument("--out", required=True)
    lift.set_defaults(func=run_lift_3d)

    lift_multiview = subparsers.add_parser("lift-3d-multiview", help="Lift sparse front/side video views to canonical 3D motion.")
    lift_multiview.add_argument("--front-a", required=True)
    lift_multiview.add_argument("--front-b", required=True)
    lift_multiview.add_argument("--side-a", required=True)
    lift_multiview.add_argument("--side-b", required=True)
    lift_multiview.add_argument("--out", required=True)
    lift_multiview.add_argument("--model", default="yolo11l-pose.pt")
    lift_multiview.add_argument("--stride", type=int, default=3)
    lift_multiview.add_argument("--conf-threshold", type=float, default=None)
    lift_multiview.add_argument("--min-confidence", type=float, default=0.3)
    lift_multiview.add_argument("--smooth-alpha", type=float, default=None)
    lift_multiview.add_argument("--device", default=None)
    lift_multiview.set_defaults(func=run_lift_3d_multiview)

    validate = subparsers.add_parser("validate-motion", help="Validate canonical motion file.")
    validate.add_argument("--motion", required=True)
    validate.set_defaults(func=run_validate_motion)

    plot3d = subparsers.add_parser("plot-3d", help="Build browser-interactive 3D skeleton plot HTML.")
    plot3d.add_argument("--motion", required=True)
    plot3d.add_argument("--out", required=True)
    plot3d.add_argument("--fps", type=float, default=None)
    plot3d.add_argument("--min-confidence", type=float, default=0.0)
    plot3d.add_argument("--open-browser", action="store_true")
    plot3d.add_argument(
        "--trace-joints",
        default="pelvis,head,left_wrist,right_wrist,left_foot,right_foot",
        help="Comma-separated canonical joints to draw historical trajectory traces.",
    )
    plot3d.set_defaults(func=run_plot_3d)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
