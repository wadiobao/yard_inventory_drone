"""Local end-to-end v0 simulator running without ROS 2 or Gazebo.

Loads a preloaded YardMap, pre-drawn FlightRoute, and ExpectedSnapshot, runs
pre-flight safety validation, renders physically consistent synthetic nadir
camera frames stamped with real OpenCV AprilTags and QR codes, then runs the
identical perception, slot assignment, and 6-state reconciliation pipeline.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detectors import (
    CompositeVehicleDetector,
    build_default_detector,
    render_apriltag_patch,
    render_qr_patch,
)
from .evidence_manager import (
    ContinuousFrameRecorder,
    EvidenceSelectionSummary,
    select_unique_code_evidence,
)
from .flight_logger import FlightLogRecorder
from .geometry import (
    distance_2d,
    project_enu_to_nadir_pixel,
    project_nadir_pixel_to_enu,
)
from .io_loader import (
    atomic_write_json,
    export_assignments_csv,
    load_expected_snapshot,
    load_flight_route,
    load_yard_map,
)
from .models import (
    CameraModel,
    ExpectedSnapshot,
    FlightRoute,
    GeoreferencedSighting,
    Point2D,
    PoseEnu,
    ReconciliationReport,
    RouteValidationResult,
    YardMap,
)
from .reconciler import reconcile_inventory
from .route_validator import SafetyLimits, validate_route
from .sdf_parser import extract_sdf_tag_placements
from .slot_assigner import SlotAssigner

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SimulatedVehicle:
    """Ground-truth vehicle placement rendered into synthetic nadir frames (never leaked to reconciler)."""

    east_m: float
    north_m: float
    source_type: str
    apriltag_id: Optional[int] = None
    qr_code: Optional[str] = None
    rtk_ok: bool = True


@dataclass(frozen=True)
class SimulationOutputs:
    """Paths and summary objects produced by one local v0 simulation run."""

    validation: RouteValidationResult
    reconciliation: Optional[ReconciliationReport]
    flight_log_path: Path
    csv_path: Optional[Path]
    report_json_path: Optional[Path]
    frames_rendered: int
    evidence_summary: Optional[EvidenceSelectionSummary] = None


def build_vehicles_from_sdf(sdf_path: Path) -> List[SimulatedVehicle]:
    """Build synthetic camera vehicle markers matching the exact tag poses inside a Gazebo SDF world."""
    vehicles: List[SimulatedVehicle] = []
    for _, tag_e, tag_n, tag_id in extract_sdf_tag_placements(sdf_path):
        if tag_id is None:
            continue
        vehicles.append(
            SimulatedVehicle(
                east_m=tag_e,
                north_m=tag_n,
                source_type='apriltag',
                apriltag_id=tag_id,
            )
        )
    return vehicles


def build_default_demo_vehicles(yard_map: YardMap) -> List[SimulatedVehicle]:
    """Create the v0 demo yard placement exercising all 6 reconciliation states without ground-truth shortcuts."""
    centers = {slot.slot_id: slot.center for slot in yard_map.slots if slot.center is not None}

    def at_slot(slot_id: str) -> Tuple[float, float]:
        pt = centers[slot_id]
        return (pt.east_m, pt.north_m)

    return [
        # KHOP: expected at A-01
        SimulatedVehicle(*at_slot('A-01'), source_type='apriltag', apriltag_id=101),
        # SAI_O (swap): QR-only vehicle (no plate, Case 9) expected at A-03, parked in A-02
        SimulatedVehicle(*at_slot('A-02'), source_type='qr', qr_code='QR-VF9-0003'),
        # SAI_O (swap): expected at A-02, parked in A-03
        SimulatedVehicle(*at_slot('A-03'), source_type='apriltag', apriltag_id=102),
        # A-04 intentionally empty -> VIN-VFE-0004 becomes THIEU
        # KHOP: expected at B-01
        SimulatedVehicle(*at_slot('B-01'), source_type='apriltag', apriltag_id=105),
        # LAC_BAI: registered to YARD_DEMO_B in system_catalog, parked in B-02
        SimulatedVehicle(*at_slot('B-02'), source_type='apriltag', apriltag_id=201),
        # NGOAI_GSM: unknown QR parked in B-03
        SimulatedVehicle(*at_slot('B-03'), source_type='qr', qr_code='QR-EXT-999'),
        # CHUA_XAC_DINH: vehicle parked outside any slot polygon (>0.6m east of B-04)
        SimulatedVehicle(east_m=16.3, north_m=19.5, source_type='qr', qr_code='QR-AISLE-777'),
        # KHOP motorbikes at M-01 (AprilTag) and M-02 (QR only)
        SimulatedVehicle(*at_slot('M-01'), source_type='apriltag', apriltag_id=301),
        SimulatedVehicle(*at_slot('M-02'), source_type='qr', qr_code='QR-EVO-0102'),
    ]


def _stamp_marker(canvas: np.ndarray, patch: np.ndarray, center_u: float, center_v: float) -> bool:
    img_h, img_w = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    x0 = int(round(center_u)) - pw // 2
    y0 = int(round(center_v)) - ph // 2
    if x0 < 0 or y0 < 0 or x0 + pw > img_w or y0 + ph > img_h:
        return False
    canvas[y0 : y0 + ph, x0 : x0 + pw] = patch
    return True


def _render_synthetic_frame(
    pose: PoseEnu,
    vehicles: Sequence[SimulatedVehicle],
    camera: CameraModel,
    image_size_wh: Tuple[int, int],
) -> np.ndarray:
    """Render a grayscale nadir frame containing real OpenCV AprilTags and QR codes visible from pose."""
    img_w, img_h = image_size_wh
    canvas = np.full((img_h, img_w), 175, dtype=np.uint8)
    for veh in vehicles:
        u, v = project_enu_to_nadir_pixel(
            Point2D(east_m=veh.east_m, north_m=veh.north_m), image_size_wh, pose, camera
        )
        if veh.source_type == 'apriltag' and veh.apriltag_id is not None:
            patch = render_apriltag_patch(veh.apriltag_id, size_px=84)
            _stamp_marker(canvas, patch, u, v)
        elif veh.source_type == 'qr' and veh.qr_code:
            patch = render_qr_patch(veh.qr_code, size_px=108)
            _stamp_marker(canvas, patch, u, v)
    return canvas


def _save_debug_overlay(
    gray_frame: np.ndarray,
    yard_map: YardMap,
    pose: PoseEnu,
    camera: CameraModel,
    annotations: Sequence[Tuple[float, float, str]],
    out_path: Path,
) -> None:
    """Project yard parking slots and detected vehicle labels onto a debug PNG."""
    bgr = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2BGR)
    img_h, img_w = bgr.shape[:2]
    for slot in yard_map.slots:
        pts = [
            project_enu_to_nadir_pixel(vertex, (img_w, img_h), pose, camera)
            for vertex in slot.polygon
        ]
        poly_np = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
        cv2.polylines(bgr, [poly_np], isClosed=True, color=(255, 190, 0), thickness=1)
        if slot.center is not None:
            cu, cv_y = project_enu_to_nadir_pixel(slot.center, (img_w, img_h), pose, camera)
            if 0 <= cu < img_w and 0 <= cv_y < img_h:
                cv2.putText(
                    bgr,
                    slot.slot_id,
                    (int(cu) - 18, int(cv_y) + 52),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 220, 100),
                    1,
                )

    for u, v, label in annotations:
        cv2.circle(bgr, (int(round(u)), int(round(v))), 5, (0, 255, 0), -1)
        cv2.putText(
            bgr,
            label,
            (max(8, int(round(u)) - 48), max(18, int(round(v)) - 56)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 220, 0),
            2,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), bgr)


def _find_visible_slots(
    yard_map: YardMap, pose: PoseEnu, camera: CameraModel, image_size_wh: Tuple[int, int]
) -> List[str]:
    img_w, img_h = image_size_wh
    visible: List[str] = []
    for slot in yard_map.slots:
        if slot.center is None:
            continue
        u, v = project_enu_to_nadir_pixel(slot.center, image_size_wh, pose, camera)
        if 20.0 <= u <= img_w - 20.0 and 20.0 <= v <= img_h - 20.0:
            visible.append(slot.slot_id)
    return visible


def _sample_leg_poses(
    start_pose: PoseEnu, end_pose: PoseEnu, step_m: float = 2.0
) -> List[PoseEnu]:
    """Interpolate continuous capture poses along a flight segment between waypoints."""
    dist = math.hypot(end_pose.east_m - start_pose.east_m, end_pose.north_m - start_pose.north_m)
    steps = max(1, int(math.ceil(dist / max(step_m, 0.5))))
    poses: List[PoseEnu] = []
    for i in range(1, steps + 1):
        ratio = i / steps
        poses.append(
            PoseEnu(
                east_m=start_pose.east_m + (end_pose.east_m - start_pose.east_m) * ratio,
                north_m=start_pose.north_m + (end_pose.north_m - start_pose.north_m) * ratio,
                alt_m=start_pose.alt_m + (end_pose.alt_m - start_pose.alt_m) * ratio,
                yaw_deg=end_pose.yaw_deg,
            )
        )
    return poses


def run_local_simulation(
    yard_map: YardMap,
    route: FlightRoute,
    snapshot: ExpectedSnapshot,
    output_dir: Path,
    vehicles: Optional[Sequence[SimulatedVehicle]] = None,
    save_debug_frames: bool = False,
    save_continuous_evidence: bool = True,
) -> SimulationOutputs:
    """Execute a complete pre-mapped v0 sortie locally and persist CSV, JSON report, evidence, and flight log."""
    output_dir.mkdir(parents=True, exist_ok=True)
    flight_log_path = output_dir / 'flight_log.json'
    recorder = FlightLogRecorder(route.route_id, yard_map.yard_id, execution_mode='local_simulator')

    validation = validate_route(yard_map, route, SafetyLimits())
    recorder.record_validation(validation)
    if not validation.is_valid:
        recorder.record_incident(
            'ROUTE_VALIDATION_FAILED',
            '; '.join(v.message for v in validation.violations if v.severity == 'error'),
        )
        recorder.finalize('VALIDATION_FAILED')
        recorder.save(flight_log_path)
        return SimulationOutputs(
            validation=validation,
            reconciliation=None,
            flight_log_path=flight_log_path,
            csv_path=None,
            report_json_path=None,
            frames_rendered=0,
            evidence_summary=None,
        )

    sim_vehicles = list(vehicles) if vehicles is not None else build_default_demo_vehicles(yard_map)
    rtk_by_code: Dict[str, bool] = {}
    for veh in sim_vehicles:
        if veh.source_type == 'apriltag' and veh.apriltag_id is not None:
            rtk_by_code[f'TAG:{veh.apriltag_id}'] = veh.rtk_ok
        elif veh.source_type == 'qr' and veh.qr_code:
            rtk_by_code[veh.qr_code] = veh.rtk_ok

    camera = CameraModel(focal_length_px=1100.0, ground_elevation_m=0.0, vehicle_height_m=1.3)
    image_size = (960, 720)
    detector: CompositeVehicleDetector = build_default_detector(enable_apriltag=True, enable_qr=True)
    assigner = SlotAssigner(yard_map)
    scanned_slots = set()

    evidence_dir = output_dir / 'evidence'
    frame_recorder = ContinuousFrameRecorder(evidence_dir=evidence_dir, capture_interval_sec=0.0)
    if save_continuous_evidence:
        frame_recorder.start()

    battery_pct = 100.0
    prev_pt = Point2D(
        east_m=yard_map.home_position.east_m, north_m=yard_map.home_position.north_m
    )
    prev_scan_pose: Optional[PoseEnu] = None
    frames_rendered = 0

    for wp in route.waypoints:
        alt_m = route.resolved_altitude(wp)
        speed_mps = route.resolved_speed(wp)
        wp_pt = Point2D(east_m=wp.east_m, north_m=wp.north_m)
        leg_sec = distance_2d(prev_pt, wp_pt) / speed_mps + wp.hover_sec
        battery_pct = max(0.0, battery_pct - (leg_sec / 60.0) * 4.0)
        prev_pt = wp_pt

        pose = PoseEnu(east_m=wp.east_m, north_m=wp.north_m, alt_m=alt_m, yaw_deg=wp.yaw_deg)
        recorder.record_waypoint(wp.wp_id, pose, battery_pct, wp.action)
        recorder.record_telemetry(pose, battery_pct)

        # Capture continuous frames along the leg from previous scan waypoint to current waypoint
        if save_continuous_evidence and prev_scan_pose is not None:
            for interp_pose in _sample_leg_poses(prev_scan_pose, pose, step_m=2.0)[:-1]:
                leg_frame = _render_synthetic_frame(interp_pose, sim_vehicles, camera, image_size)
                frame_recorder.capture(leg_frame, pose_enu=interp_pose, waypoint_id=wp.wp_id, force=True)
        prev_scan_pose = pose

        if wp.action != 'hover_capture':
            continue

        frame = _render_synthetic_frame(pose, sim_vehicles, camera, image_size)
        frames_rendered += 1
        if save_continuous_evidence:
            frame_recorder.capture(frame, pose_enu=pose, waypoint_id=wp.wp_id, force=True)
        scanned_slots.update(_find_visible_slots(yard_map, pose, camera, image_size))

        annotations: List[Tuple[float, float, str]] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        for det in detector.detect(frame):
            wx, wy, c_dist, gsd = project_nadir_pixel_to_enu(
                (det.center_u, det.center_v), image_size, pose, camera
            )
            rec = assigner.ingest(
                GeoreferencedSighting(
                    source_type=det.source_type,
                    raw_code=det.raw_code,
                    world_east_m=wx,
                    world_north_m=wy,
                    center_dist_px=c_dist,
                    drone_alt_m=alt_m,
                    gsd_m_per_px=gsd,
                    rtk_ok=rtk_by_code.get(det.raw_code, True),
                    timestamp_utc=now_iso,
                    waypoint_id=wp.wp_id,
                )
            )
            annotations.append(
                (det.center_u, det.center_v, f'{det.raw_code} [{rec.assigned_slot_id or "UNASSIGNED"}]')
            )

        if save_debug_frames:
            _save_debug_overlay(
                frame,
                yard_map,
                pose,
                camera,
                annotations,
                output_dir / 'debug_frames' / f'{wp.wp_id}.png',
            )

    recorder.finalize('COMPLETED')
    recorder.save(flight_log_path)

    evidence_summary: Optional[EvidenceSelectionSummary] = None
    if save_continuous_evidence and frame_recorder.frame_count > 0:
        frame_recorder.stop()
        evidence_summary = select_unique_code_evidence(
            frames_dir=frame_recorder.raw_dir,
            output_dir=evidence_dir,
            detector=detector,
            manifest_path=frame_recorder.manifest_path,
        )

    records = assigner.get_records()
    report = reconcile_inventory(
        snapshot=snapshot,
        assignments=records,
        total_slots=len(yard_map.slots),
        scanned_slot_ids=scanned_slots,
    )
    csv_path = export_assignments_csv(records, output_dir / 'yard_inventory_results.csv', snapshot)
    report_json_path = atomic_write_json(
        output_dir / 'reconciliation_report.json', report.model_dump()
    )

    return SimulationOutputs(
        validation=validation,
        reconciliation=report,
        flight_log_path=flight_log_path,
        csv_path=csv_path,
        report_json_path=report_json_path,
        frames_rendered=frames_rendered,
        evidence_summary=evidence_summary,
    )


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Run local v0 yard inventory simulation on a preloaded map and pre-drawn route.'
    )
    parser.add_argument('--map', required=True, dest='map_path', help='Path to yard_map YAML/JSON')
    parser.add_argument('--route', required=True, dest='route_path', help='Path to flight_route YAML/JSON')
    parser.add_argument(
        '--snapshot', required=True, dest='snapshot_path', help='Path to expected_snapshot YAML/JSON'
    )
    parser.add_argument(
        '--output-dir',
        default='build_v0_demo_out',
        dest='output_dir',
        help='Directory to write CSV, reconciliation report, and flight log',
    )
    parser.add_argument(
        '--save-debug-frames',
        action='store_true',
        help='Save annotated synthetic camera frames into <output-dir>/debug_frames/',
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for running and inspecting the v0 pre-mapped flight scenario."""
    logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
    args = _parse_args(argv)

    yard_map = load_yard_map(args.map_path)
    route = load_flight_route(args.route_path)
    snapshot = load_expected_snapshot(args.snapshot_path)

    map_path = Path(args.map_path)
    vehicles = build_vehicles_from_sdf(map_path) if map_path.suffix.lower() == '.sdf' else None

    outputs = run_local_simulation(
        yard_map=yard_map,
        route=route,
        snapshot=snapshot,
        output_dir=Path(args.output_dir),
        vehicles=vehicles,
        save_debug_frames=bool(args.save_debug_frames),
    )

    if not outputs.validation.is_valid or outputs.reconciliation is None:
        logger.error('Route validation failed with %d violations.', len(outputs.validation.violations))
        for violation in outputs.validation.violations:
            logger.error('  [%s] %s', violation.code, violation.message)
        return 1

    rep = outputs.reconciliation
    logger.info(
        'Simulation COMPLETED | distance=%.1fm | frames=%d | coverage=%.1f%% (%d/%d)',
        outputs.validation.total_distance_m,
        outputs.frames_rendered,
        rep.slot_coverage_pct,
        rep.covered_slots,
        rep.total_slots,
    )
    logger.info('Reconciliation summary: %s', rep.summary_counts)
    if outputs.evidence_summary is not None:
        ev = outputs.evidence_summary
        logger.info(
            'Evidence selection: scanned %d raw frames -> %d unique codes (%d distinct source frames) in %s',
            ev.total_frames_scanned,
            ev.total_unique_codes,
            ev.distinct_source_frames_used,
            ev.selected_dir,
        )
    logger.info('Outputs saved to %s', Path(args.output_dir).resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
