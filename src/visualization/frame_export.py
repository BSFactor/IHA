from __future__ import annotations

from pathlib import Path


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("OpenCV (cv2) is required for frame export.") from exc
    return cv2


def export_png_frame(frame: "object", out_dir: str | Path, frame_index: int) -> Path:
    cv2 = _require_cv2()
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"frame_{frame_index:06d}.png"
    cv2.imwrite(str(path), frame)
    return path

