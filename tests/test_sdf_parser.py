"""Unit and end-to-end tests for Gazebo SDF parsing against yard_inventory_world.sdf."""

import csv
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import cv2

from yard_inventory_drone.core.detectors import AprilTagDetector
from yard_inventory_drone.core.io_loader import (
    load_expected_snapshot,
    load_flight_route,
    load_yard_map,
)
from yard_inventory_drone.core.local_simulator import (
    build_vehicles_from_sdf,
    run_local_simulation,
)
from yard_inventory_drone.core.models import FlightRoute, Waypoint
from yard_inventory_drone.core.route_validator import SafetyLimits, validate_route
from yard_inventory_drone.core.sdf_parser import extract_sdf_tag_placements

REPO_ROOT = Path(__file__).resolve().parents[1]
SDF_PATH = REPO_ROOT / 'yard_inventory_drone' / 'worlds' / 'yard_inventory_world.sdf'
GT_CSV_PATH = REPO_ROOT / 'yard_inventory_drone' / 'worlds' / 'yard_ground_truth.csv'
SDF_ROUTE_PATH = REPO_ROOT / 'config' / 'v0_sdf' / 'flight_route_sdf.yaml'
SDF_SNAPSHOT_PATH = REPO_ROOT / 'config' / 'v0_sdf' / 'expected_snapshot_sdf.yaml'


class TestSdfParser(unittest.TestCase):
    """Verify SDF -> YardMap parsing, obstacle extraction, route safety, and e2e ground-truth accuracy."""

    def test_parses_real_yard_inventory_world_sdf(self) -> None:
        yard_map = load_yard_map(SDF_PATH)
        self.assertEqual(yard_map.yard_id, 'yard_inventory_world')
        self.assertIsNotNone(yard_map.origin)
        assert yard_map.origin is not None
        self.assertAlmostEqual(yard_map.origin.lat, 20.9921, places=4)
        self.assertAlmostEqual(yard_map.origin.lon, 105.9447, places=4)
        self.assertEqual(yard_map.home_position.east_m, 0.0)
        self.assertEqual(yard_map.home_position.north_m, 0.0)

        self.assertEqual(len(yard_map.slots), 25)
        slot_ids = {s.slot_id for s in yard_map.slots}
        self.assertIn('car_00', slot_ids)
        self.assertIn('car_23', slot_ids)
        self.assertIn('car_tarped_edgecase', slot_ids)

        obstacles_by_id = {obs.zone_id: obs for obs in yard_map.obstacles}
        self.assertEqual(set(obstacles_by_id.keys()), {'warehouse_north', 'light_pole_west', 'light_pole_east'})
        self.assertAlmostEqual(obstacles_by_id['warehouse_north'].height_m, 9.0, places=3)
        self.assertAlmostEqual(obstacles_by_id['light_pole_west'].height_m, 10.0, places=3)
        self.assertAlmostEqual(obstacles_by_id['light_pole_east'].height_m, 10.0, places=3)

    def test_extracted_tag_positions_match_ground_truth_csv(self) -> None:
        placements = {name: (e, n, tag_id) for name, e, n, tag_id in extract_sdf_tag_placements(SDF_PATH)}
        with GT_CSV_PATH.open('r', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 25)
        for row in rows:
            name = row['model_name']
            self.assertIn(name, placements)
            e, n, tag_id = placements[name]
            if row['status'] == 'tagged':
                self.assertEqual(tag_id, int(row['tag_id']))
                self.assertAlmostEqual(e, float(row['tag_x_e']), places=3)
                self.assertAlmostEqual(n, float(row['tag_y_n']), places=3)
            else:
                self.assertIsNone(tag_id)

    def test_parses_rotated_pose_in_custom_sdf(self) -> None:
        yaw_90 = math.pi / 2.0
        xml_content = f"""<?xml version="1.0"?>
        <sdf version="1.9">
          <world name="rotated_test">
            <model name="car_rot">
              <static>true</static>
              <pose>10.0 20.0 0 0 0 {yaw_90:.6f}</pose>
              <link name="body">
                <collision name="c"><geometry><box><size>4.0 2.0 1.0</size></box></geometry></collision>
              </link>
            </model>
          </world>
        </sdf>"""
        with tempfile.TemporaryDirectory() as tmp_dir:
            sdf_file = Path(tmp_dir) / 'rot.sdf'
            sdf_file.write_text(xml_content, encoding='utf-8')
            yard_map = load_yard_map(sdf_file)
            poly = yard_map.slots[0].polygon
            span_e = max(p.east_m for p in poly) - min(p.east_m for p in poly)
            span_n = max(p.north_m for p in poly) - min(p.north_m for p in poly)
            # After 90 deg CCW rotation, length (4.4m) aligns with North and width (2.4m) with East
            self.assertAlmostEqual(span_e, 2.4, places=2)
            self.assertAlmostEqual(span_n, 4.4, places=2)

    def test_sdf_route_validation_accepts_safe_route_and_rejects_low_warehouse_leg(self) -> None:
        yard_map = load_yard_map(SDF_PATH)
        safe_route = load_flight_route(SDF_ROUTE_PATH)
        safe_result = validate_route(yard_map, safe_route)
        self.assertTrue(safe_result.is_valid, msg=str(safe_result.violations))

        # Low-altitude leg flying right into warehouse_north (height 9.0m, N 29..39)
        unsafe_route = FlightRoute(
            route_id='HIT_WAREHOUSE',
            yard_id='yard_inventory_world',
            waypoints=[Waypoint(wp_id='WP-LOW', east_m=18.0, north_m=30.0, alt_m=7.5)],
        )
        unsafe_result = validate_route(yard_map, unsafe_route, SafetyLimits())
        self.assertFalse(unsafe_result.is_valid)
        self.assertIn('OBSTACLE_CLEARANCE_VIOLATION', {v.code for v in unsafe_result.violations})

    def test_end_to_end_simulation_directly_on_sdf_matches_ground_truth(self) -> None:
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
                save_debug_frames=False,
            )
            self.assertTrue(result.validation.is_valid)
            self.assertIsNotNone(result.reconciliation)
            assert result.reconciliation is not None

            counts = result.reconciliation.summary_counts
            self.assertEqual(counts['KHOP'], 24)
            self.assertEqual(counts['THIEU'], 1)
            self.assertEqual(counts['SAI_O'], 0)
            self.assertEqual(counts['LAC_BAI'], 0)
            self.assertEqual(counts['NGOAI_GSM'], 0)
            self.assertEqual(counts['CHUA_XAC_DINH'], 0)
            self.assertEqual(result.reconciliation.slot_coverage_pct, 100.0)

            # Verify every projected AprilTag coordinate against yard_ground_truth.csv (<= 0.05m error)
            gt_by_tag = {}
            with GT_CSV_PATH.open('r', encoding='utf-8') as handle:
                for row in csv.DictReader(handle):
                    if row['status'] == 'tagged':
                        gt_by_tag[f"TAG:{int(row['tag_id'])}"] = (
                            float(row['tag_x_e']),
                            float(row['tag_y_n']),
                        )

            assert result.csv_path is not None
            with result.csv_path.open('r', encoding='utf-8') as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows), 24)
            for row in csv_rows:
                gt_e, gt_n = gt_by_tag[row['raw_code']]
                err = math.hypot(float(row['east_m']) - gt_e, float(row['north_m']) - gt_n)
                self.assertLessEqual(err, 0.05, msg=f"Projection error too high for {row['raw_code']}: {err:.4f}m")

    def test_all_sdf_referenced_apriltag_textures_exist_and_decode(self) -> None:
        root = ET.parse(SDF_PATH).getroot()
        albedo_paths = [elem.text.strip() for elem in root.findall('.//albedo_map') if elem.text]
        self.assertEqual(len(albedo_paths), 24)
        detector = AprilTagDetector()

        for idx, rel_path in enumerate(albedo_paths):
            tex_file = SDF_PATH.parent / rel_path
            self.assertTrue(tex_file.is_file(), msg=f'Missing Gazebo texture: {tex_file}')
            gray = cv2.imread(str(tex_file), cv2.IMREAD_GRAYSCALE)
            self.assertIsNotNone(gray)
            detections = detector.detect(gray)
            self.assertEqual(
                {d.raw_code for d in detections},
                {f'TAG:{idx}'},
                msg=f'Texture {tex_file} failed to decode as TAG:{idx}',
            )

    def test_all_sdf_referenced_3d_meshes_exist_and_have_geometry(self) -> None:
        root = ET.parse(SDF_PATH).getroot()
        mesh_uris = sorted({elem.text.strip() for elem in root.findall('.//mesh/uri') if elem.text})
        self.assertEqual(len(mesh_uris), 7)
        for rel_uri in mesh_uris:
            mesh_file = SDF_PATH.parent / rel_uri
            self.assertTrue(mesh_file.is_file(), msg=f'Missing 3D mesh file: {mesh_file}')
            content = mesh_file.read_text(encoding='utf-8')
            self.assertIn('\nv ', content)
            self.assertIn('\nf ', content)


if __name__ == '__main__':
    unittest.main()
