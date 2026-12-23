"""Unit and integration tests for continuous scan frame capture and unique-code evidence selection."""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from yard_inventory_drone.core.detectors import render_apriltag_patch, render_qr_patch
from yard_inventory_drone.core.evidence_manager import (
    ContinuousFrameRecorder,
    select_unique_code_evidence,
)
from yard_inventory_drone.core.io_loader import (
    load_expected_snapshot,
    load_flight_route,
    load_yard_map,
)
from yard_inventory_drone.core.local_simulator import (
    build_vehicles_from_sdf,
    run_local_simulation,
)
from yard_inventory_drone.core.models import PoseEnu

REPO_ROOT = Path(__file__).resolve().parents[1]
SDF_PATH = REPO_ROOT / 'yard_inventory_drone' / 'worlds' / 'yard_inventory_world.sdf'
SDF_ROUTE_PATH = REPO_ROOT / 'config' / 'v0_sdf' / 'flight_route_sdf.yaml'
SDF_SNAPSHOT_PATH = REPO_ROOT / 'config' / 'v0_sdf' / 'expected_snapshot_sdf.yaml'


def _stamp_centered(canvas: np.ndarray, patch: np.ndarray, cx: int, cy: int) -> None:
    ph, pw = patch.shape[:2]
    x0 = cx - pw // 2
    y0 = cy - ph // 2
    canvas[y0 : y0 + ph, x0 : x0 + pw] = patch


class TestEvidenceManager(unittest.TestCase):
    """Verify continuous frame recording and K-codes-from-N-frames unique evidence selection."""

    def test_continuous_frame_recorder_respects_lifecycle_and_interval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            recorder = ContinuousFrameRecorder(evidence_dir=tmp_dir, capture_interval_sec=0.5)
            frame = np.full((240, 320, 3), 120, dtype=np.uint8)
            pose = PoseEnu(east_m=5.0, north_m=8.0, alt_m=15.0, yaw_deg=0.0)

            # Ignored before start()
            self.assertIsNone(recorder.capture(frame, pose_enu=pose, now_mono=1.0))

            recorder.start()
            self.assertIsNotNone(recorder.capture(frame, pose_enu=pose, now_mono=1.0))
            # Throttled within 0.5s window
            self.assertIsNone(recorder.capture(frame, pose_enu=pose, now_mono=1.2))
            # Accepted after 0.5s elapsed
            self.assertIsNotNone(recorder.capture(frame, pose_enu=pose, now_mono=1.6))

            manifest_path = recorder.stop()
            # Ignored after stop()
            self.assertIsNone(recorder.capture(frame, pose_enu=pose, now_mono=5.0))

            self.assertEqual(recorder.frame_count, 2)
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertEqual(manifest['total_frames'], 2)
            self.assertEqual(len(list((Path(tmp_dir) / 'raw_frames').glob('*.jpg'))), 2)

    def test_select_unique_code_evidence_picks_distinct_frames_for_each_qr_and_tag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_dir = Path(tmp_dir) / 'raw_frames'
            raw_dir.mkdir(parents=True, exist_ok=True)

            # Create N=12 overlapping frames containing K=4 unique codes (2 QR + 2 AprilTag)
            codes = [
                ('qr', 'QR-CAR-01'),
                ('qr', 'QR-CAR-02'),
                ('tag', 10),
                ('tag', 11),
            ]
            for frame_idx in range(12):
                canvas = np.full((720, 960), 175, dtype=np.uint8)
                # Each frame contains two adjacent codes shifting across the frame
                first = codes[frame_idx % 4]
                second = codes[(frame_idx + 1) % 4]
                for slot_idx, (kind, val) in enumerate((first, second)):
                    cx = 320 + slot_idx * 320 + (frame_idx % 3 - 1) * 30
                    cy = 360
                    patch = render_qr_patch(str(val), size_px=120) if kind == 'qr' else render_apriltag_patch(int(val), size_px=90)
                    _stamp_centered(canvas, patch, cx, cy)
                cv2.imwrite(str(raw_dir / f'frame_{frame_idx + 1:04d}.jpg'), canvas)

            summary = select_unique_code_evidence(frames_dir=raw_dir, output_dir=Path(tmp_dir))
            self.assertEqual(summary.total_frames_scanned, 12)
            self.assertEqual(summary.total_unique_codes, 4)
            self.assertEqual(summary.distinct_source_frames_used, 4)
            self.assertEqual(
                {e.raw_code for e in summary.entries},
                {'QR-CAR-01', 'QR-CAR-02', 'TAG:10', 'TAG:11'},
            )
            self.assertTrue(all(e.distinct_source_frame for e in summary.entries))
            self.assertEqual(len(list(summary.selected_dir.glob('*.jpg'))), 4)

    def test_select_unique_code_evidence_handles_n_less_than_k_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            raw_dir = Path(tmp_dir) / 'raw_frames'
            raw_dir.mkdir(parents=True, exist_ok=True)
            canvas = np.full((720, 960), 175, dtype=np.uint8)
            _stamp_centered(canvas, render_qr_patch('QR-ONLY-A', size_px=120), 280, 360)
            _stamp_centered(canvas, render_qr_patch('QR-ONLY-B', size_px=120), 680, 360)
            cv2.imwrite(str(raw_dir / 'frame_0001.jpg'), canvas)

            summary = select_unique_code_evidence(frames_dir=raw_dir, output_dir=Path(tmp_dir))
            self.assertEqual(summary.total_frames_scanned, 1)
            self.assertEqual(summary.total_unique_codes, 2)
            self.assertEqual(summary.distinct_source_frames_used, 1)
            self.assertEqual(len(list(summary.selected_dir.glob('*.jpg'))), 2)

    def test_sdf_continuous_simulation_selects_24_distinct_evidence_frames_for_24_tags(self) -> None:
        yard_map = load_yard_map(SDF_PATH)
        route = load_flight_route(SDF_ROUTE_PATH)
        snapshot = load_expected_snapshot(SDF_SNAPSHOT_PATH)
        vehicles = build_vehicles_from_sdf(SDF_PATH)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            result = run_local_simulation(
                yard_map=yard_map,
                route=route,
                snapshot=snapshot,
                output_dir=out_dir,
                vehicles=vehicles,
                save_continuous_evidence=True,
            )
            self.assertIsNotNone(result.evidence_summary)
            assert result.evidence_summary is not None
            ev = result.evidence_summary
            self.assertGreaterEqual(ev.total_frames_scanned, 24)
            self.assertEqual(ev.total_unique_codes, 24)
            self.assertEqual(ev.distinct_source_frames_used, 24)
            self.assertEqual(len(list(ev.selected_dir.glob('*.jpg'))), 24)


if __name__ == '__main__':
    unittest.main()
