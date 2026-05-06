import json
from pathlib import Path

from simple_yolo_pose_editor.yolo_pose_json import extract_frames, load_pose_file, save_pose_file


def test_load_summary_results_and_save(tmp_path: Path):
    src = {
        "video": "demo.mp4",
        "results": [
            {
                "frame_index": 0,
                "image_shape_hwc": [100, 200, 3],
                "boxes_xyxy": [],
                "boxes_conf": [],
                "boxes_cls": [],
                "keypoints_xy": [[[0.0, 0.0] for _ in range(17)]],
                "keypoints_xyn": [[[0.0, 0.0] for _ in range(17)]],
                "keypoints_conf": [[0.0 for _ in range(17)]],
                "source_frame_path": "x.png",
                "annotated_frame_path": "y.png",
            }
        ],
    }
    in_file = tmp_path / "pose.json"
    in_file.write_text(json.dumps(src), encoding="utf-8")

    loaded = load_pose_file(in_file)
    frames = extract_frames(loaded, use_edited=True)
    assert len(frames) == 1
    frames[0]["keypoints_conf"][0][3] = 1.0
    out_file = tmp_path / "edited.json"
    save_pose_file(loaded, out_file)

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["results"][0]["keypoints_conf"][0][3] == 1.0
    assert payload["edit_meta"]["edited"] is True

