"""End-to-end tests for the local v0 simulator using real synthetic AprilTag and QR frames."""

import json
from pathlib import Path
import tempfile
import unittest

from yard_inventory_drone.core.io_loader import (
    load_expected_snapshot,
    load_flight_route,
    load_yard_map,
)
from yard_inventory_drone.core.local_simulator import run_local_simulation
from yard_inventory_drone.core.models import FlightRoute, Waypoint

DEMO_DIR = Path(__file__).resolve().parents[1] / 'config' / 'v0_demo'


class TestLocalSimulatorE2E(unittest.TestCase):
    """Verify full v0 pre-mapped flight -> OpenCV decode -> slot assign -> 6-state reconcile flow."""

    def setUp(self) -> None:
        self.yard_map = load_yard_map(DEMO_DIR / 'yard_map_demo.yaml')
        self.route = load_flight_route(DEMO_DIR / 'flight_route_demo.yaml')
        self.snapshot = load_expected_snapshot(DEMO_DIR / 'expected_snapshot_demo.yaml')

    def test_v0_demo_runs_end_to_end_and_classifies_all_six_states(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            result = run_local_simulation(
                yard_map=self.yard_map,
                route=self.route,
                snapshot=self.snapshot,
                output_dir=out_dir,
                save_debug_frames=True,
            )

            self.assertTrue(result.validation.is_valid)
            self.assertEqual(result.frames_rendered, 5)
            self.assertIsNotNone(result.reconciliation)
            assert result.reconciliation is not None

            counts = result.reconciliation.summary_counts
            self.assertEqual(counts['KHOP'], 4)
            self.assertEqual(counts['SAI_O'], 2)
            self.assertEqual(counts['THIEU'], 1)
            self.assertEqual(counts['LAC_BAI'], 1)
            self.assertEqual(counts['NGOAI_GSM'], 1)
            self.assertEqual(counts['CHUA_XAC_DINH'], 1)
            self.assertEqual(result.reconciliation.slot_coverage_pct, 100.0)

            self.assertTrue(result.flight_log_path.is_file())
            self.assertIsNotNone(result.csv_path)
            self.assertTrue(result.csv_path.is_file())  # type: ignore[union-attr]
            self.assertIsNotNone(result.report_json_path)
            self.assertTrue(result.report_json_path.is_file())  # type: ignore[union-attr]

            flight_log = json.loads(result.flight_log_path.read_text(encoding='utf-8'))
            self.assertEqual(flight_log['status'], 'COMPLETED')
            self.assertEqual(len(flight_log['waypoints_visited']), 6)

            debug_pngs = list((out_dir / 'debug_frames').glob('*.png'))
            self.assertEqual(len(debug_pngs), 5)

    def test_invalid_route_blocks_flight_and_logs_incident(self) -> None:
        unsafe_route = FlightRoute(
            route_id='UNSAFE_DEMO',
            yard_id='YARD_DEMO_A',
            waypoints=[Waypoint(wp_id='WP-BAD', east_m=29.0, north_m=21.0, alt_m=12.0)],
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            result = run_local_simulation(
                yard_map=self.yard_map,
                route=unsafe_route,
                snapshot=self.snapshot,
                output_dir=out_dir,
            )
            self.assertFalse(result.validation.is_valid)
            self.assertEqual(result.frames_rendered, 0)
            self.assertIsNone(result.reconciliation)

            flight_log = json.loads(result.flight_log_path.read_text(encoding='utf-8'))
            self.assertEqual(flight_log['status'], 'VALIDATION_FAILED')
            self.assertEqual(len(flight_log['incidents']), 1)


if __name__ == '__main__':
    unittest.main()
