"""Unit tests for AprilTag + QR composite detection and synthetic nadir projection."""

import unittest

import numpy as np

from yard_inventory_drone.core.detectors import (
    build_default_detector,
    render_apriltag_patch,
    render_qr_patch,
)
from yard_inventory_drone.core.geometry import (
    project_enu_to_nadir_pixel,
    project_nadir_pixel_to_enu,
)
from yard_inventory_drone.core.models import CameraModel, Point2D, PoseEnu


def _stamp_centered(canvas: np.ndarray, patch: np.ndarray, cx: int, cy: int) -> None:
    ph, pw = patch.shape[:2]
    x0 = cx - pw // 2
    y0 = cy - ph // 2
    canvas[y0 : y0 + ph, x0 : x0 + pw] = patch


class TestDetectorsAndProjection(unittest.TestCase):
    """Verify real OpenCV AprilTag and QR decoding plus metric ENU recovery."""

    def test_composite_detector_reads_apriltag_and_qr_in_same_frame(self) -> None:
        canvas = np.full((720, 960), 180, dtype=np.uint8)
        camera = CameraModel(focal_length_px=1100.0, ground_elevation_m=0.0, vehicle_height_m=1.3)
        pose = PoseEnu(east_m=10.0, north_m=10.0, alt_m=12.0, yaw_deg=0.0)

        tag_world = Point2D(east_m=8.5, north_m=10.5)
        qr_world = Point2D(east_m=11.5, north_m=9.5)

        u_tag, v_tag = project_enu_to_nadir_pixel(tag_world, (960, 720), pose, camera)
        u_qr, v_qr = project_enu_to_nadir_pixel(qr_world, (960, 720), pose, camera)

        _stamp_centered(canvas, render_apriltag_patch(101, size_px=90), int(round(u_tag)), int(round(v_tag)))
        _stamp_centered(canvas, render_qr_patch('QR-VF9-0003', size_px=120), int(round(u_qr)), int(round(v_qr)))

        detector = build_default_detector(enable_apriltag=True, enable_qr=True)
        detections = detector.detect(canvas)
        by_code = {d.raw_code: d for d in detections}

        self.assertIn('TAG:101', by_code)
        self.assertIn('QR-VF9-0003', by_code)

        wx_tag, wy_tag, _, _ = project_nadir_pixel_to_enu(
            (by_code['TAG:101'].center_u, by_code['TAG:101'].center_v), (960, 720), pose, camera
        )
        self.assertAlmostEqual(wx_tag, tag_world.east_m, delta=0.10)
        self.assertAlmostEqual(wy_tag, tag_world.north_m, delta=0.10)

        wx_qr, wy_qr, _, _ = project_nadir_pixel_to_enu(
            (by_code['QR-VF9-0003'].center_u, by_code['QR-VF9-0003'].center_v), (960, 720), pose, camera
        )
        self.assertAlmostEqual(wx_qr, qr_world.east_m, delta=0.15)
        self.assertAlmostEqual(wy_qr, qr_world.north_m, delta=0.15)

    def test_qr_detector_decodes_multiple_qr_codes_in_one_frame(self) -> None:
        canvas = np.full((720, 960), 175, dtype=np.uint8)
        _stamp_centered(canvas, render_qr_patch('QR-EXT-999', size_px=120), 300, 360)
        _stamp_centered(canvas, render_qr_patch('QR-AISLE-777', size_px=120), 680, 360)
        detector = build_default_detector(enable_apriltag=False, enable_qr=True)
        codes = {d.raw_code for d in detector.detect(canvas)}
        self.assertEqual(codes, {'QR-EXT-999', 'QR-AISLE-777'})


if __name__ == '__main__':
    unittest.main()
