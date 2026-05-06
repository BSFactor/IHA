from simple_yolo_pose_editor.canvas import map_display_to_image, map_image_to_display


def test_display_image_round_trip_center():
    img_w, img_h = 1920, 1080
    widget_w, widget_h = 1000, 700
    ix, iy = 960.0, 540.0
    dx, dy = map_image_to_display(ix, iy, img_w, img_h, widget_w, widget_h)
    rx, ry = map_display_to_image(dx, dy, img_w, img_h, widget_w, widget_h)
    assert abs(rx - ix) < 1e-6
    assert abs(ry - iy) < 1e-6

