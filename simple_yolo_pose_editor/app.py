from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .main_window import create_main_window_class


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="simple_yolo_pose_editor")
    parser.add_argument("--pose", required=False, help="Input YOLO pose JSON file")
    parser.add_argument("--out", required=False, help="Default output path for edited JSON")
    parser.add_argument("--out-dir", required=False, help="Default output directory")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        raise SystemExit("PySide6 is required. Install with: pip install PySide6") from exc

    print("Starting simple_yolo_pose_editor...")
    app = QApplication(sys.argv)

    pose_path = str(Path(args.pose)) if args.pose else None
    default_out = None
    if args.out:
        default_out = Path(args.out)
    elif args.out_dir and pose_path:
        pose_obj = Path(pose_path)
        default_out = Path(args.out_dir) / f"{pose_obj.stem}_edited.json"

    MainWindow = create_main_window_class()
    window = MainWindow(pose_path=pose_path, out_path=(str(default_out) if default_out else None))
    window.show()
    print("Editor window opened.")
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
