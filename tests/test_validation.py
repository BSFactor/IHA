from simple_yolo_pose_editor.validation import validate_and_normalize_frame


def _frame_template():
    return {
        "frame_index": 10,
        "image_shape_hwc": [100, 200, 3],
        "boxes_xyxy": [],
        "boxes_conf": [],
        "boxes_cls": [],
        "keypoints_xy": [[[250.0, -10.0] for _ in range(17)]],
        "keypoints_xyn": [[[9.0, -4.0] for _ in range(17)]],
        "keypoints_conf": [[2.0 for _ in range(17)]],
        "source_frame_path": "x.png",
        "annotated_frame_path": "y.png",
    }


def test_validation_clamps_ranges():
    frame = _frame_template()
    errors = validate_and_normalize_frame(frame)
    assert not errors
    for i in range(17):
        x, y = frame["keypoints_xy"][0][i]
        xn, yn = frame["keypoints_xyn"][0][i]
        conf = frame["keypoints_conf"][0][i]
        assert 0.0 <= x <= 200.0
        assert 0.0 <= y <= 100.0
        assert 0.0 <= xn <= 1.0
        assert 0.0 <= yn <= 1.0
        assert 0.0 <= conf <= 1.0

