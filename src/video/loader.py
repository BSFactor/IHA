from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        if self.fps <= 0:
            return 0.0
        return self.frame_count / self.fps


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (cv2) is required for video loading. Install opencv-python."
        ) from exc
    return cv2


def load_video_metadata(video_path: str | Path) -> VideoMetadata:
    cv2 = _require_cv2()
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    capture.release()

    return VideoMetadata(
        path=str(path),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
    )


def iter_video_frames(
    video_path: str | Path, *, max_frames: int | None = None, stride: int = 1
) -> Iterator[tuple[int, "object"]]:
    if stride < 1:
        raise ValueError("stride must be >= 1")

    cv2 = _require_cv2()
    path = Path(video_path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    frame_index = -1
    yielded = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % stride != 0:
                continue
            yield frame_index, frame
            yielded += 1
            if max_frames is not None and yielded >= max_frames:
                break
    finally:
        capture.release()

