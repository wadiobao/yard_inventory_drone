"""Unit tests for ENU/NED transforms, nadir camera projection, and 2D polygon geometry."""

import math
import unittest

from yard_inventory_drone.core.geometry import (
    distance_point_to_segment,
    enu_to_ned,
    min_distance_point_to_polygon,
    min_distance_segment_to_polygon,
    ned_to_enu,
    point_in_polygon,
    project_enu_to_nadir_pixel,
    project_nadir_pixel_to_enu,
    quaternion_to_yaw_rad,
    segments_intersect,
    yaw_to_quaternion,
)
from yard_inventory_drone.core.models import CameraModel, Point2D, PoseEnu


class TestGeometry(unittest.TestCase):
    """Verify spatial transforms and clearance geometry across edge cases."""

    def test_enu_ned_round_trip(self) -> None:
        ned = enu_to_ned(east_m=12.5, north_m=30.0, alt_m=15.0)
        self.assertEqual(ned, (30.0, 12.5, -15.0))
        enu = ned_to_enu(*ned)
        self.assertEqual(enu, (12.5, 30.0, 15.0))

    def test_yaw_quaternion_round_trip(self) -> None:
        for deg in (-179.0, -90.0, 0.0, 45.0, 90.0, 135.0):
            rad = math.radians(deg)
            q = yaw_to_quaternion(rad)
            recovered = quaternion_to_yaw_rad(*q)
            self.assertAlmostEqual(recovered, rad, places=6)

    def test_nadir_projection_round_trip_all_cardinal_headings(self) -> None:
        camera = CameraModel(focal_length_px=1000.0, ground_elevation_m=0.0, vehicle_height_m=1.3)
        img_size = (1000, 800)
        target = Point2D(east_m=14.2, north_m=19.7)

        for yaw_deg in (0.0, 90.0, 180.0, 270.0, 37.5):
            pose = PoseEnu(east_m=12.0, north_m=18.0, alt_m=13.3, yaw_deg=yaw_deg)
            u, v = project_enu_to_nadir_pixel(target, img_size, pose, camera)
            wx, wy, _, gsd = project_nadir_pixel_to_enu((u, v), img_size, pose, camera)
            self.assertAlmostEqual(wx, target.east_m, places=6)
            self.assertAlmostEqual(wy, target.north_m, places=6)
            self.assertAlmostEqual(gsd, 0.012, places=6)

    def test_nadir_projection_direction_matches_compass_heading(self) -> None:
        camera = CameraModel(focal_length_px=1000.0, ground_elevation_m=0.0, vehicle_height_m=0.0)
        # Facing East (90 deg): top of image (v < v0) must point East (+X), right (u > u0) must point South (-Y)
        pose_east = PoseEnu(east_m=10.0, north_m=20.0, alt_m=10.0, yaw_deg=90.0)
        wx_top, wy_top, _, _ = project_nadir_pixel_to_enu((500.0, 300.0), (1000, 800), pose_east, camera)
        self.assertAlmostEqual(wx_top, 11.0, places=6)
        self.assertAlmostEqual(wy_top, 20.0, places=6)

        wx_right, wy_right, _, _ = project_nadir_pixel_to_enu((600.0, 400.0), (1000, 800), pose_east, camera)
        self.assertAlmostEqual(wx_right, 10.0, places=6)
        self.assertAlmostEqual(wy_right, 19.0, places=6)

    def test_point_in_polygon_inside_edge_outside_and_concave(self) -> None:
        square = [
            Point2D(east_m=0.0, north_m=0.0),
            Point2D(east_m=10.0, north_m=0.0),
            Point2D(east_m=10.0, north_m=10.0),
            Point2D(east_m=0.0, north_m=10.0),
        ]
        self.assertTrue(point_in_polygon(Point2D(east_m=5.0, north_m=5.0), square))
        self.assertTrue(point_in_polygon(Point2D(east_m=0.0, north_m=5.0), square))
        self.assertFalse(point_in_polygon(Point2D(east_m=10.1, north_m=5.0), square))

        # L-shaped concave polygon
        l_shape = [
            Point2D(east_m=0.0, north_m=0.0),
            Point2D(east_m=10.0, north_m=0.0),
            Point2D(east_m=10.0, north_m=4.0),
            Point2D(east_m=4.0, north_m=4.0),
            Point2D(east_m=4.0, north_m=10.0),
            Point2D(east_m=0.0, north_m=10.0),
        ]
        self.assertTrue(point_in_polygon(Point2D(east_m=2.0, north_m=8.0), l_shape))
        self.assertFalse(point_in_polygon(Point2D(east_m=8.0, north_m=8.0), l_shape))

    def test_segment_distance_and_polygon_clearance(self) -> None:
        nfz = [
            Point2D(east_m=10.0, north_m=10.0),
            Point2D(east_m=14.0, north_m=10.0),
            Point2D(east_m=14.0, north_m=14.0),
            Point2D(east_m=10.0, north_m=14.0),
        ]
        # Segment slicing straight across the polygon even though both endpoints are outside
        dist_slice = min_distance_segment_to_polygon(
            Point2D(east_m=5.0, north_m=12.0), Point2D(east_m=20.0, north_m=12.0), nfz
        )
        self.assertEqual(dist_slice, 0.0)

        # Segment passing 2.0m south of polygon
        dist_near = min_distance_segment_to_polygon(
            Point2D(east_m=5.0, north_m=8.0), Point2D(east_m=20.0, north_m=8.0), nfz
        )
        self.assertAlmostEqual(dist_near, 2.0, places=6)

        # Point outside
        self.assertAlmostEqual(
            min_distance_point_to_polygon(Point2D(east_m=10.0, north_m=7.0), nfz), 3.0, places=6
        )
        self.assertEqual(
            distance_point_to_segment(
                Point2D(east_m=5.0, north_m=5.0),
                Point2D(east_m=5.0, north_m=5.0),
                Point2D(east_m=5.0, north_m=5.0),
            ),
            0.0,
        )
        self.assertTrue(
            segments_intersect(
                Point2D(east_m=0.0, north_m=0.0),
                Point2D(east_m=2.0, north_m=2.0),
                Point2D(east_m=0.0, north_m=2.0),
                Point2D(east_m=2.0, north_m=0.0),
            )
        )


if __name__ == '__main__':
    unittest.main()
