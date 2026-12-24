"""Tests for coordinate conversion between normalized YOLO and pixel space."""
import pytest

from forfire.data.annotations import Box

W, H = 1280, 720


def test_centred_box():
    box = Box(0.5, 0.5, 0.25, 0.5)
    assert box.to_xyxy_pixels(W, H) == pytest.approx([480.0, 180.0, 800.0, 540.0])


def test_box_touching_origin():
    box = Box(0.1, 0.2, 0.2, 0.4)
    assert box.to_xyxy_pixels(W, H) == pytest.approx([0.0, 0.0, 256.0, 288.0])


def test_full_image_box():
    box = Box(0.5, 0.5, 1.0, 1.0)
    assert box.to_xyxy_pixels(W, H) == pytest.approx([0.0, 0.0, W, H])


def test_aspect_ratio_is_preserved_by_pixel_space():
    # A square normalized box is not square in pixels on a 16:9 image.
    box = Box(0.5, 0.5, 0.5, 0.5)
    x1, y1, x2, y2 = box.to_xyxy_pixels(W, H)
    assert (x2 - x1) == pytest.approx(640.0)
    assert (y2 - y1) == pytest.approx(360.0)


def test_xyxy_roundtrip_to_normalized():
    x1, y1, x2, y2 = Box(0.3, 0.7, 0.2, 0.1).to_xyxy_pixels(W, H)
    back = Box(
        (x1 + x2) / 2 / W,
        (y1 + y2) / 2 / H,
        (x2 - x1) / W,
        (y2 - y1) / H,
    )
    assert (back.x_center, back.y_center, back.width, back.height) == pytest.approx(
        (0.3, 0.7, 0.2, 0.1)
    )


def test_different_image_sizes_scale_boxes():
    box = Box(0.5, 0.5, 0.5, 0.5)
    assert box.to_xyxy_pixels(640, 360) == pytest.approx([160.0, 90.0, 480.0, 270.0])
