from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from .coco_schema import JOINT_NAMES
from .validation import validate_and_normalize_frame
from .yolo_pose_json import extract_frames, load_pose_file, save_pose_file


def create_main_window_class():
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QAction, QKeySequence
    from PySide6.QtWidgets import (
        QCheckBox,
        QComboBox,
        QFileDialog,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QSlider,
        QVBoxLayout,
        QWidget,
    )

    from .canvas import create_pose_canvas_widget

    PoseCanvas = create_pose_canvas_widget()

    class MainWindow(QMainWindow):
        def __init__(self, pose_path: str | None = None, out_path: str | None = None) -> None:
            super().__init__()
            self.setWindowTitle("Simple YOLO Pose Editor")

            self.pose_data: Dict[str, object] | None = None
            self.pose_path: Path | None = Path(pose_path) if pose_path else None
            self.source_dir: Path | None = None
            self.original_frames: List[Dict[str, object]] = []
            self.edited_frames: List[Dict[str, object]] = []
            self.current_index = 0
            self.default_out_path: Path | None = Path(out_path) if out_path else None
            self.selected_joint = 0

            self.canvas = PoseCanvas()
            self.canvas.on_joint_selected = self._on_joint_selected
            self.canvas.on_joint_moved = self._on_joint_moved
            self.canvas.on_joint_disabled = self._on_joint_disabled

            self.choose_source_dir_btn = QPushButton("Choose Source Dir...")
            self.pose_file_combo = QComboBox()
            self.load_pose_btn = QPushButton("Load Pose JSON")

            self.prev_btn = QPushButton("Previous")
            self.next_btn = QPushButton("Next")
            self.save_btn = QPushButton("Save")
            self.save_as_btn = QPushButton("Save As")
            self.output_dir_btn = QPushButton("Output Dir...")
            self.reset_btn = QPushButton("Reset Joint")
            self.disable_btn = QPushButton("Disable Joint")
            self.frame_slider = QSlider(Qt.Horizontal)
            self.frame_slider.setMinimum(0)
            self.frame_slider.setMaximum(0)
            self.frame_slider.setValue(0)
            self.joint_combo = QComboBox()
            for i, name in enumerate(JOINT_NAMES):
                self.joint_combo.addItem(f"{i}: {name}", i)
            self.conf_label = QLabel("Confidence: --")
            self.frame_label = QLabel("Frame: --")
            self.source_dir_label = QLabel("Source Dir: (not selected)")
            self.output_path_label = QLabel("Output: (not set)")
            self.labels_toggle = QCheckBox("Joint Labels")
            self.eye_ear_toggle = QCheckBox("Show Eyes/Ears")
            self.boxes_toggle = QCheckBox("Show Boxes")
            self.eye_ear_toggle.setChecked(False)

            ctrl = QWidget()
            layout = QVBoxLayout(ctrl)
            layout.addWidget(self.canvas, stretch=1)

            source_row = QHBoxLayout()
            source_row.addWidget(self.choose_source_dir_btn)
            source_row.addWidget(self.pose_file_combo, stretch=1)
            source_row.addWidget(self.load_pose_btn)
            layout.addLayout(source_row)
            layout.addWidget(self.source_dir_label)

            controls = QGridLayout()
            controls.addWidget(self.prev_btn, 0, 0)
            controls.addWidget(self.next_btn, 0, 1)
            controls.addWidget(self.frame_slider, 0, 2, 1, 4)
            controls.addWidget(self.frame_label, 0, 6)
            controls.addWidget(QLabel("Selected Joint"), 1, 0)
            controls.addWidget(self.joint_combo, 1, 1, 1, 2)
            controls.addWidget(self.conf_label, 1, 3, 1, 2)
            controls.addWidget(self.reset_btn, 1, 5)
            controls.addWidget(self.disable_btn, 1, 6)

            toggles = QHBoxLayout()
            toggles.addWidget(self.labels_toggle)
            toggles.addWidget(self.eye_ear_toggle)
            toggles.addWidget(self.boxes_toggle)
            toggles.addStretch(1)
            toggles.addWidget(self.output_dir_btn)
            toggles.addWidget(self.save_btn)
            toggles.addWidget(self.save_as_btn)

            layout.addLayout(controls)
            layout.addLayout(toggles)
            layout.addWidget(self.output_path_label)
            self.setCentralWidget(ctrl)

            self.choose_source_dir_btn.clicked.connect(self.choose_source_dir)
            self.load_pose_btn.clicked.connect(self.load_selected_pose)
            self.prev_btn.clicked.connect(self.prev_frame)
            self.next_btn.clicked.connect(self.next_frame)
            self.frame_slider.valueChanged.connect(self.set_frame_index)
            self.joint_combo.currentIndexChanged.connect(self._on_joint_combo)
            self.reset_btn.clicked.connect(self.reset_selected_joint)
            self.disable_btn.clicked.connect(self.disable_selected_joint)
            self.save_btn.clicked.connect(self.save_default)
            self.save_as_btn.clicked.connect(self.save_as)
            self.output_dir_btn.clicked.connect(self.choose_output_dir)
            self.labels_toggle.toggled.connect(self._sync_canvas_options)
            self.eye_ear_toggle.toggled.connect(self._sync_canvas_options)
            self.boxes_toggle.toggled.connect(self._sync_canvas_options)

            self._register_shortcuts()
            self._sync_canvas_options()
            self._set_controls_enabled(False)
            self.refresh_view()

            if self.pose_path and self.pose_path.exists():
                try:
                    self._load_pose_file(self.pose_path)
                except Exception as exc:
                    QMessageBox.critical(self, "Load Error", str(exc))

        def _register_shortcuts(self) -> None:
            acts = [
                ("Left", self.prev_frame),
                ("Right", self.next_frame),
                ("S", self.save_default),
                ("D", self.disable_selected_joint),
                ("Delete", self.disable_selected_joint),
                ("R", self.reset_selected_joint),
                ("H", lambda: self.labels_toggle.setChecked(not self.labels_toggle.isChecked())),
                ("E", lambda: self.eye_ear_toggle.setChecked(not self.eye_ear_toggle.isChecked())),
                ("B", lambda: self.boxes_toggle.setChecked(not self.boxes_toggle.isChecked())),
            ]
            for seq, fn in acts:
                action = QAction(self)
                action.setShortcut(QKeySequence(seq))
                action.triggered.connect(fn)
                self.addAction(action)

        def _sync_canvas_options(self) -> None:
            self.canvas.set_display_options(
                show_labels=self.labels_toggle.isChecked(),
                show_eye_ear=self.eye_ear_toggle.isChecked(),
                show_boxes=self.boxes_toggle.isChecked(),
            )

        def _set_controls_enabled(self, enabled: bool) -> None:
            for widget in [
                self.prev_btn,
                self.next_btn,
                self.save_btn,
                self.save_as_btn,
                self.output_dir_btn,
                self.reset_btn,
                self.disable_btn,
                self.frame_slider,
                self.joint_combo,
            ]:
                widget.setEnabled(enabled)

        def choose_source_dir(self) -> None:
            chosen = QFileDialog.getExistingDirectory(self, "Choose source directory")
            if not chosen:
                return
            self.source_dir = Path(chosen)
            self.source_dir_label.setText(f"Source Dir: {self.source_dir}")
            self._populate_pose_combo()

        def _populate_pose_combo(self) -> None:
            self.pose_file_combo.clear()
            if self.source_dir is None:
                return
            valid_paths: List[Path] = []
            for p in sorted(self.source_dir.rglob("*.json")):
                try:
                    payload = load_pose_file(p)
                    frames = extract_frames(payload, use_edited=True)
                    if frames:
                        valid_paths.append(p)
                except Exception:
                    continue
            for p in valid_paths:
                self.pose_file_combo.addItem(str(p.relative_to(self.source_dir)), str(p))
            if self.pose_file_combo.count() == 0:
                QMessageBox.information(self, "No JSON Found", "No valid pose JSON files were found in that directory.")

        def load_selected_pose(self) -> None:
            if self.pose_file_combo.count() == 0:
                QMessageBox.warning(self, "No pose file", "Choose a source directory containing pose JSON first.")
                return
            full_path = Path(self.pose_file_combo.currentData())
            try:
                self._load_pose_file(full_path)
            except Exception as exc:
                QMessageBox.critical(self, "Load Error", str(exc))

        def _load_pose_file(self, pose_path: Path) -> None:
            pose_data = load_pose_file(pose_path)
            original = extract_frames(pose_data, use_edited=False)
            edited = extract_frames(pose_data, use_edited=True)
            if not edited:
                raise ValueError("Pose JSON contains no frames")
            for idx, frame in enumerate(edited):
                errors = validate_and_normalize_frame(frame)
                if errors:
                    raise ValueError(f"Invalid frame at index {idx}: {'; '.join(errors)}")

            self.pose_data = pose_data
            self.pose_path = pose_path
            self.original_frames = original
            self.edited_frames = edited
            self.current_index = 0
            if self.default_out_path is None:
                self.default_out_path = pose_path.parent / f"{pose_path.stem}_edited.json"
            self.frame_slider.setMaximum(max(0, len(self.edited_frames) - 1))
            self._set_controls_enabled(True)
            self.refresh_view()

        def current_frame(self) -> Dict[str, object]:
            return self.edited_frames[self.current_index]

        def current_original_frame(self) -> Dict[str, object]:
            return self.original_frames[self.current_index]

        def refresh_view(self) -> None:
            if not self.edited_frames:
                self.canvas.set_frame(None)  # type: ignore[arg-type]
                self.frame_label.setText("Frame: --")
                self.conf_label.setText("Confidence: --")
                self.output_path_label.setText(f"Output: {self.default_out_path or '(not set)'}")
                return

            frame = self.current_frame()
            self.canvas.set_frame(frame)
            self.canvas.set_selected_joint(self.selected_joint)
            self.frame_label.setText(f"Frame: {self.current_index} / {max(0, len(self.edited_frames)-1)}")
            self.output_path_label.setText(f"Output: {self.default_out_path}")
            conf = float(frame["keypoints_conf"][0][self.selected_joint])
            self.conf_label.setText(f"Confidence: {conf:.2f}")
            if self.frame_slider.value() != self.current_index:
                self.frame_slider.blockSignals(True)
                self.frame_slider.setValue(self.current_index)
                self.frame_slider.blockSignals(False)
            if self.joint_combo.currentIndex() != self.selected_joint:
                self.joint_combo.blockSignals(True)
                self.joint_combo.setCurrentIndex(self.selected_joint)
                self.joint_combo.blockSignals(False)

        def set_frame_index(self, idx: int) -> None:
            if not self.edited_frames:
                return
            self.current_index = max(0, min(len(self.edited_frames) - 1, int(idx)))
            self.refresh_view()

        def prev_frame(self) -> None:
            self.set_frame_index(self.current_index - 1)

        def next_frame(self) -> None:
            self.set_frame_index(self.current_index + 1)

        def _clamp_to_image(self, x: float, y: float) -> tuple[float, float]:
            h, w, _ = self.current_frame()["image_shape_hwc"]
            return (max(0.0, min(float(w), float(x))), max(0.0, min(float(h), float(y))))

        def _on_joint_selected(self, joint_index: int) -> None:
            self.selected_joint = joint_index
            self.refresh_view()

        def _on_joint_combo(self, combo_index: int) -> None:
            self.selected_joint = combo_index
            self.refresh_view()

        def _set_joint_xy_conf(self, frame: Dict[str, object], joint_index: int, x: float, y: float, conf: float) -> None:
            h, w, _ = frame["image_shape_hwc"]
            cx, cy = self._clamp_to_image(x, y)
            frame["keypoints_xy"][0][joint_index] = [cx, cy]
            frame["keypoints_xyn"][0][joint_index] = [cx / float(w), cy / float(h)]
            frame["keypoints_conf"][0][joint_index] = max(0.0, min(1.0, float(conf)))

        def _on_joint_moved(self, joint_index: int, x: float, y: float) -> None:
            if not self.edited_frames:
                return
            frame = self.current_frame()
            self.selected_joint = joint_index
            self._set_joint_xy_conf(frame, joint_index, x, y, 1.0)
            self.refresh_view()

        def _on_joint_disabled(self, joint_index: int) -> None:
            self.selected_joint = joint_index
            self.disable_selected_joint()

        def disable_selected_joint(self) -> None:
            if not self.edited_frames:
                return
            frame = self.current_frame()
            joint = frame["keypoints_xy"][0][self.selected_joint]
            self._set_joint_xy_conf(frame, self.selected_joint, float(joint[0]), float(joint[1]), 0.0)
            self.refresh_view()

        def reset_selected_joint(self) -> None:
            if not self.edited_frames:
                return
            frame = self.current_frame()
            orig = self.current_original_frame()
            frame["keypoints_xy"][0][self.selected_joint] = list(orig["keypoints_xy"][0][self.selected_joint])
            frame["keypoints_xyn"][0][self.selected_joint] = list(orig["keypoints_xyn"][0][self.selected_joint])
            frame["keypoints_conf"][0][self.selected_joint] = float(orig["keypoints_conf"][0][self.selected_joint])
            self.refresh_view()

        def validate_all(self) -> List[str]:
            problems: List[str] = []
            for idx, frame in enumerate(self.edited_frames):
                errs = validate_and_normalize_frame(frame)
                for e in errs:
                    problems.append(f"frame {idx}: {e}")
            return problems

        def save_default(self) -> None:
            if not self.pose_data or not self.default_out_path:
                QMessageBox.warning(self, "Nothing loaded", "Load a pose JSON before saving.")
                return
            self._save_to_path(Path(self.default_out_path))

        def choose_output_dir(self) -> None:
            if not self.pose_path:
                QMessageBox.warning(self, "Nothing loaded", "Load a pose JSON before setting output dir.")
                return
            out_dir = QFileDialog.getExistingDirectory(self, "Choose output directory")
            if not out_dir:
                return
            self.default_out_path = Path(out_dir) / f"{self.pose_path.stem}_edited.json"
            self.refresh_view()

        def save_as(self) -> None:
            if not self.pose_data:
                QMessageBox.warning(self, "Nothing loaded", "Load a pose JSON before saving.")
                return
            path, _ = QFileDialog.getSaveFileName(self, "Save edited pose JSON", "", "JSON Files (*.json)")
            if not path:
                return
            self.default_out_path = Path(path)
            self._save_to_path(Path(path))

        def _save_to_path(self, path: Path) -> None:
            if not self.pose_data:
                return
            errors = self.validate_all()
            if errors:
                QMessageBox.critical(self, "Validation Error", "\n".join(errors[:20]))
                return
            save_pose_file(self.pose_data, path)
            QMessageBox.information(self, "Saved", f"Saved edited pose data to:\n{path}")

    return MainWindow
