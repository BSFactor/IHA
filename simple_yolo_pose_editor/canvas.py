from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from .coco_schema import EYE_EAR_INDICES, JOINT_NAMES, SKELETON_EDGES


def map_display_to_image(
    disp_x: float,
    disp_y: float,
    img_w: int,
    img_h: int,
    widget_w: int,
    widget_h: int,
) -> Tuple[float, float]:
    if img_w <= 0 or img_h <= 0 or widget_w <= 0 or widget_h <= 0:
        return (0.0, 0.0)
    scale = min(float(widget_w) / float(img_w), float(widget_h) / float(img_h))
    draw_w = img_w * scale
    draw_h = img_h * scale
    off_x = (widget_w - draw_w) * 0.5
    off_y = (widget_h - draw_h) * 0.5
    x = (disp_x - off_x) / scale
    y = (disp_y - off_y) / scale
    return (x, y)


def map_image_to_display(
    img_x: float,
    img_y: float,
    img_w: int,
    img_h: int,
    widget_w: int,
    widget_h: int,
) -> Tuple[float, float]:
    if img_w <= 0 or img_h <= 0 or widget_w <= 0 or widget_h <= 0:
        return (0.0, 0.0)
    scale = min(float(widget_w) / float(img_w), float(widget_h) / float(img_h))
    draw_w = img_w * scale
    draw_h = img_h * scale
    off_x = (widget_w - draw_w) * 0.5
    off_y = (widget_h - draw_h) * 0.5
    x = off_x + img_x * scale
    y = off_y + img_y * scale
    return (x, y)


class PoseCanvasAdapter:
    """Non-Qt adapter used by tests and the widget for coordinate/selection logic."""

    def __init__(self) -> None:
        self.select_radius_px = 14.0

    def nearest_joint(
        self,
        click_disp: Tuple[float, float],
        keypoints_xy: list,
        img_size: Tuple[int, int],
        widget_size: Tuple[int, int],
        show_eye_ear: bool,
    ) -> Optional[int]:
        best_idx: Optional[int] = None
        best_dist = 1e9
        for idx, xy in enumerate(keypoints_xy):
            if not show_eye_ear and idx in EYE_EAR_INDICES:
                continue
            disp = map_image_to_display(
                float(xy[0]),
                float(xy[1]),
                img_size[0],
                img_size[1],
                widget_size[0],
                widget_size[1],
            )
            d = math.hypot(disp[0] - click_disp[0], disp[1] - click_disp[1])
            if d < best_dist:
                best_dist = d
                best_idx = idx
        if best_idx is not None and best_dist <= self.select_radius_px:
            return best_idx
        return None


def create_pose_canvas_widget():
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
    from PySide6.QtWidgets import QWidget

    class PoseCanvas(QWidget):
        on_joint_selected: Optional[Callable[[int], None]] = None
        on_joint_moved: Optional[Callable[[int, float, float], None]] = None
        on_joint_disabled: Optional[Callable[[int], None]] = None

        def __init__(self) -> None:
            super().__init__()
            self.setMinimumSize(640, 480)
            self._image: Optional[QImage] = None
            self._frame: Optional[Dict[str, object]] = None
            self._selected_joint: Optional[int] = None
            self._dragging = False
            self._show_labels = False
            self._show_eye_ear = False
            self._show_boxes = False
            self._adapter = PoseCanvasAdapter()

        def set_display_options(self, *, show_labels: bool, show_eye_ear: bool, show_boxes: bool) -> None:
            self._show_labels = show_labels
            self._show_eye_ear = show_eye_ear
            self._show_boxes = show_boxes
            self.update()

        def set_selected_joint(self, joint_index: int) -> None:
            self._selected_joint = joint_index
            self.update()

        def set_frame(self, frame: Dict[str, object] | None) -> None:
            self._frame = frame
            if frame is None:
                self._image = None
                self.update()
                return
            source = Path(str(frame.get("source_frame_path", "")))
            image = QImage(str(source))
            self._image = image if not image.isNull() else None
            self.update()

        def paintEvent(self, _event) -> None:
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor(18, 18, 18))
            if self._frame is None:
                painter.setPen(QColor(200, 200, 200))
                painter.drawText(20, 30, "No pose loaded. Choose a source directory and pose JSON.")
                return
            if self._image is None:
                painter.setPen(QColor(220, 80, 80))
                painter.drawText(20, 30, "Image not found. Check source_frame_path.")
                return

            img_w = self._image.width()
            img_h = self._image.height()
            widget_w = self.width()
            widget_h = self.height()
            scale = min(widget_w / img_w, widget_h / img_h)
            draw_w = int(round(img_w * scale))
            draw_h = int(round(img_h * scale))
            off_x = int(round((widget_w - draw_w) * 0.5))
            off_y = int(round((widget_h - draw_h) * 0.5))
            painter.drawPixmap(off_x, off_y, QPixmap.fromImage(self._image).scaled(draw_w, draw_h, Qt.KeepAspectRatio, Qt.SmoothTransformation))

            keypoints_xy = self._frame["keypoints_xy"][0]
            keypoints_conf = self._frame["keypoints_conf"][0]

            pen_edge = QPen(QColor(90, 210, 255))
            pen_edge.setWidth(2)
            painter.setPen(pen_edge)

            for a_idx, b_idx in SKELETON_EDGES:
                if not self._show_eye_ear and (a_idx in EYE_EAR_INDICES or b_idx in EYE_EAR_INDICES):
                    continue
                if float(keypoints_conf[a_idx]) <= 0.0 or float(keypoints_conf[b_idx]) <= 0.0:
                    continue
                a = map_image_to_display(float(keypoints_xy[a_idx][0]), float(keypoints_xy[a_idx][1]), img_w, img_h, widget_w, widget_h)
                b = map_image_to_display(float(keypoints_xy[b_idx][0]), float(keypoints_xy[b_idx][1]), img_w, img_h, widget_w, widget_h)
                painter.drawLine(int(a[0]), int(a[1]), int(b[0]), int(b[1]))

            if self._show_boxes:
                boxes = self._frame.get("boxes_xyxy", [])
                if boxes:
                    box = boxes[0]
                    x0, y0 = map_image_to_display(float(box[0]), float(box[1]), img_w, img_h, widget_w, widget_h)
                    x1, y1 = map_image_to_display(float(box[2]), float(box[3]), img_w, img_h, widget_w, widget_h)
                    pen_box = QPen(QColor(255, 184, 71))
                    pen_box.setWidth(2)
                    painter.setPen(pen_box)
                    painter.drawRect(int(min(x0, x1)), int(min(y0, y1)), int(abs(x1 - x0)), int(abs(y1 - y0)))

            for i, xy in enumerate(keypoints_xy):
                if not self._show_eye_ear and i in EYE_EAR_INDICES:
                    continue
                px, py = map_image_to_display(float(xy[0]), float(xy[1]), img_w, img_h, widget_w, widget_h)
                conf = float(keypoints_conf[i])
                color = QColor(70, 240, 110) if conf > 0.0 else QColor(220, 70, 70)
                if self._selected_joint == i:
                    color = QColor(255, 255, 40)
                painter.setPen(QPen(color))
                painter.setBrush(color)
                painter.drawEllipse(QPointF(px, py), 5.0, 5.0)
                if self._show_labels:
                    painter.setPen(QColor(230, 230, 230))
                    painter.drawText(int(px + 7), int(py - 7), f"{i}:{JOINT_NAMES[i]}")

        def _frame_img_size(self) -> Tuple[int, int]:
            shape = self._frame.get("image_shape_hwc", [0, 0, 3]) if self._frame else [0, 0, 3]
            return (int(shape[1]), int(shape[0]))

        def mousePressEvent(self, event: QMouseEvent) -> None:
            if self._frame is None:
                return
            keypoints_xy = self._frame["keypoints_xy"][0]
            img_w, img_h = self._frame_img_size()
            near = self._adapter.nearest_joint(
                (event.position().x(), event.position().y()),
                keypoints_xy,
                (img_w, img_h),
                (self.width(), self.height()),
                self._show_eye_ear,
            )
            if event.button() == Qt.RightButton:
                if near is not None and self.on_joint_disabled:
                    self.on_joint_disabled(near)
                return

            if event.button() == Qt.LeftButton:
                if near is not None:
                    self._selected_joint = near
                    if self.on_joint_selected:
                        self.on_joint_selected(near)
                    self._dragging = True
                    self.update()
                    return
                if self._selected_joint is not None and self.on_joint_moved:
                    ix, iy = map_display_to_image(
                        event.position().x(),
                        event.position().y(),
                        img_w,
                        img_h,
                        self.width(),
                        self.height(),
                    )
                    self.on_joint_moved(self._selected_joint, ix, iy)

        def mouseMoveEvent(self, event: QMouseEvent) -> None:
            if not self._dragging or self._selected_joint is None or self._frame is None or not self.on_joint_moved:
                return
            img_w, img_h = self._frame_img_size()
            ix, iy = map_display_to_image(
                event.position().x(),
                event.position().y(),
                img_w,
                img_h,
                self.width(),
                self.height(),
            )
            self.on_joint_moved(self._selected_joint, ix, iy)

        def mouseReleaseEvent(self, event: QMouseEvent) -> None:
            if event.button() == Qt.LeftButton:
                self._dragging = False

    return PoseCanvas
