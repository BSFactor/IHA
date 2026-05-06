from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from .schemas import COCO_KEYPOINT_NAMES, PersonPose, as_keypoint_dict, compute_bbox


class PoseDetector(ABC):
    @abstractmethod
    def detect(self, frame: "object") -> List[PersonPose]:
        raise NotImplementedError


class YoloPoseDetector(PoseDetector):
    def __init__(
        self,
        *,
        model_name: str,
        conf_threshold: float = 0.25,
        device: str | None = None,
    ) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "ultralytics is required for YOLO pose extraction. Install with `pip install ultralytics`."
            ) from exc

        self._model = YOLO(model_name)
        self._conf_threshold = conf_threshold
        self._device = device

    def detect(self, frame: "object") -> List[PersonPose]:
        shape = getattr(frame, "shape", None)
        if shape is None or len(shape) < 2:
            raise ValueError("Expected frame with shape (H, W, C)")

        height = int(shape[0])
        width = int(shape[1])

        results = self._model.predict(
            source=frame,
            conf=self._conf_threshold,
            verbose=False,
            device=self._device,
        )
        if not results:
            return []

        result = results[0]
        keypoints = getattr(result, "keypoints", None)
        if keypoints is None or keypoints.xy is None:
            return []

        xy = keypoints.xy.cpu().numpy()
        if keypoints.conf is None:
            import numpy as np  # type: ignore

            conf = np.ones((xy.shape[0], len(COCO_KEYPOINT_NAMES)), dtype=float)
        else:
            conf = keypoints.conf.cpu().numpy()

        people: List[PersonPose] = []
        for person_idx in range(xy.shape[0]):
            person_keypoints = as_keypoint_dict(
                xy[person_idx], conf[person_idx], width=width, height=height
            )
            people.append(PersonPose(keypoints=person_keypoints, bbox=compute_bbox(person_keypoints)))
        return people

