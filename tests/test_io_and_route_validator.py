"""Unit tests for YAML/JSON loaders and pre-flight route safety validation."""

from pathlib import Path
import tempfile
import unittest

from pydantic import ValidationError

from yard_inventory_drone.core.io_loader import (
    atomic_write_json,
    load_expected_snapshot,
    load_flight_route,
    load_yard_map,
)
from yard_inventory_drone.core.models import FlightRoute, Waypoint
from yard_inventory_drone.core.route_validator import SafetyLimits, validate_route

DEMO_DIR = Path(__file__).resolve().parents[1] / 'config' / 'v0_demo'


class TestIoAndRouteValidator(unittest.TestCase):
    """Verify map/route/snapshot loading and every pre-flight route safety constraint."""

    def setUp(self) -> None:
        self.yard_map = load_yard_map(DEMO_DIR / 'yard_map_demo.yaml')
        self.route = load_flight_route(DEMO_DIR / 'flight_route_demo.yaml')

    def test_demo_assets_load_and_validate_cleanly(self) -> None:
        snapshot = load_expected_snapshot(DEMO_DIR / 'expected_snapshot_demo.yaml')
        self.assertEqual(self.yard_map.yard_id, 'YARD_DEMO_A')
        self.assertEqual(len(self.yard_map.slots), 12)
        self.assertEqual(len(snapshot.expected_vehicles), 7)

        report = validate_route(self.yard_map, self.route)
        self.assertTrue(report.is_valid, msg=str(report.violations))
        self.assertGreater(report.total_distance_m, 40.0)
        self.assertLess(report.estimated_battery_pct, 20.0)

    def test_rejects_waypoint_outside_boundary(self) -> None:
        bad_route = FlightRoute(
            route_id='OUTSIDE',
            yard_id='YARD_DEMO_A',
            waypoints=[Waypoint(wp_id='WP-1', east_m=40.0, north_m=10.0, alt_m=12.0)],
        )
        report = validate_route(self.yard_map, bad_route)
        self.assertFalse(report.is_valid)
        codes = {v.code for v in report.violations}
        self.assertIn('WAYPOINT_OUTSIDE_BOUNDARY', codes)

    def test_rejects_segment_slicing_through_no_fly_zone_buffer(self) -> None:
        # Both endpoints are outside NFZ (27..32, 18..25), but connecting leg slices across it
        bad_route = FlightRoute(
            route_id='SLICE_NFZ',
            yard_id='YARD_DEMO_A',
            waypoints=[
                Waypoint(wp_id='WP-1', east_m=22.0, north_m=22.0, alt_m=12.0),
                Waypoint(wp_id='WP-2', east_m=33.0, north_m=22.0, alt_m=12.0),
            ],
        )
        report = validate_route(self.yard_map, bad_route)
        self.assertFalse(report.is_valid)
        codes = {v.code for v in report.violations}
        self.assertIn('NO_FLY_ZONE_INTRUSION', codes)

    def test_obstacle_height_allows_high_flight_and_blocks_low_flight(self) -> None:
        # OBS-SHED-1 is E 17..19, N 13..15.5, height 4.5m (+2m clearance = 6.5m)
        high_route = FlightRoute(
            route_id='OVER_OBS',
            yard_id='YARD_DEMO_A',
            waypoints=[Waypoint(wp_id='WP-1', east_m=18.0, north_m=14.0, alt_m=10.0)],
        )
        self.assertTrue(validate_route(self.yard_map, high_route).is_valid)

        low_route = FlightRoute(
            route_id='HIT_OBS',
            yard_id='YARD_DEMO_A',
            waypoints=[Waypoint(wp_id='WP-1', east_m=18.0, north_m=14.0, alt_m=5.5)],
        )
        report = validate_route(self.yard_map, low_route, SafetyLimits(min_altitude_m=4.0))
        self.assertFalse(report.is_valid)
        codes = {v.code for v in report.violations}
        self.assertIn('OBSTACLE_CLEARANCE_VIOLATION', codes)

    def test_rejects_yard_id_mismatch_and_duplicate_wp_ids(self) -> None:
        wrong_yard = FlightRoute(
            route_id='WRONG',
            yard_id='YARD_DEMO_B',
            waypoints=[Waypoint(wp_id='WP-1', east_m=6.0, north_m=6.0, alt_m=12.0)],
        )
        report = validate_route(self.yard_map, wrong_yard)
        self.assertFalse(report.is_valid)
        self.assertIn('YARD_ID_MISMATCH', {v.code for v in report.violations})

        with self.assertRaises(ValidationError):
            FlightRoute(
                route_id='DUP',
                yard_id='YARD_DEMO_A',
                waypoints=[
                    Waypoint(wp_id='WP-1', east_m=6.0, north_m=6.0, alt_m=12.0),
                    Waypoint(wp_id='WP-1', east_m=8.0, north_m=6.0, alt_m=12.0),
                ],
            )

    def test_atomic_write_json_persists_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / 'nested' / 'sample.json'
            atomic_write_json(out_file, {'status': 'ok', 'count': 3})
            self.assertTrue(out_file.is_file())
            self.assertIn('"count": 3', out_file.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
