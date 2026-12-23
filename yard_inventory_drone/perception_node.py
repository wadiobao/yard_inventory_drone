"""ROS 2 Perception Node: decodes AprilTag + QR, assigns vehicles to YardMap slots, and reconciles 6 states."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Dict, Optional, Set

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from yard_inventory_drone.core.detectors import build_default_detector
from yard_inventory_drone.core.evidence_manager import (
    ContinuousFrameRecorder,
    select_unique_code_evidence,
)
from yard_inventory_drone.core.geometry import (
    project_enu_to_nadir_pixel,
    project_nadir_pixel_to_enu,
    quaternion_to_yaw_rad,
)
from yard_inventory_drone.core.io_loader import (
    atomic_write_json,
    export_assignments_csv,
    load_expected_snapshot,
    load_yard_map,
)
from yard_inventory_drone.core.models import (
    CameraModel,
    ExpectedSnapshot,
    GeoreferencedSighting,
    PoseEnu,
    SlotAssignmentRecord,
    YardMap,
)
from yard_inventory_drone.core.reconciler import reconcile_inventory
from yard_inventory_drone.core.slot_assigner import SlotAssigner


class YardPerceptionNode(Node):
    """Detects AprilTag and QR vehicle identifiers, maps them to surveyed slots, and exports reports."""

    def __init__(self) -> None:
        super().__init__('perception_node')

        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('pose_topic', '/yard_inventory/drone_pose')
        self.declare_parameter('debug_image_topic', '/yard_inventory/debug_image')
        self.declare_parameter('map_file', '')
        self.declare_parameter('snapshot_file', '')
        self.declare_parameter('enable_apriltag', True)
        self.declare_parameter('enable_qr', True)
        self.declare_parameter('apriltag_dict', 'DICT_APRILTAG_36h11')
        self.declare_parameter('focal_length_px', 1100.0)
        self.declare_parameter('ground_elevation_m', 0.0)
        self.declare_parameter('vehicle_height_m', 1.3)
        self.declare_parameter('output_csv', 'yard_inventory_results.csv')
        self.declare_parameter('reconciliation_output_json', 'reconciliation_report.json')
        self.declare_parameter('mission_status_topic', '/yard_inventory/mission_status')
        self.declare_parameter('evidence_dir', 'evidence')
        self.declare_parameter('capture_interval_sec', 0.5)
        self.declare_parameter('capture_only_during_scan', True)
        self.declare_parameter('auto_select_evidence_on_scan_end', True)

        self.bridge = CvBridge()
        self.latest_pose: Optional[PoseStamped] = None
        self._unmapped_records: Dict[str, SlotAssignmentRecord] = {}
        self._scanned_slots: Set[str] = set()
        self._evidence_selected = False

        evidence_dir = str(self.get_parameter('evidence_dir').value).strip() or 'evidence'
        capture_interval = float(self.get_parameter('capture_interval_sec').value)
        self.frame_recorder = ContinuousFrameRecorder(
            evidence_dir=evidence_dir,
            capture_interval_sec=capture_interval,
        )
        if not bool(self.get_parameter('capture_only_during_scan').value):
            self.frame_recorder.start()

        map_file = str(self.get_parameter('map_file').value).strip()
        snapshot_file = str(self.get_parameter('snapshot_file').value).strip()
        self.yard_map: Optional[YardMap] = load_yard_map(map_file) if map_file else None
        self.snapshot: Optional[ExpectedSnapshot] = (
            load_expected_snapshot(snapshot_file) if snapshot_file else None
        )
        self.assigner: Optional[SlotAssigner] = (
            SlotAssigner(self.yard_map) if self.yard_map is not None else None
        )

        self.detector = build_default_detector(
            enable_apriltag=bool(self.get_parameter('enable_apriltag').value),
            enable_qr=bool(self.get_parameter('enable_qr').value),
            apriltag_dict=str(self.get_parameter('apriltag_dict').value),
        )

        cam_topic = str(self.get_parameter('camera_topic').value)
        pose_topic = str(self.get_parameter('pose_topic').value)
        dbg_topic = str(self.get_parameter('debug_image_topic').value)
        status_topic = str(self.get_parameter('mission_status_topic').value)

        self.create_subscription(PoseStamped, pose_topic, self._on_pose, 10)
        self.create_subscription(Image, cam_topic, self._on_image, 10)
        self.create_subscription(String, status_topic, self._on_mission_status, 10)
        self.debug_pub = self.create_publisher(Image, dbg_topic, 10)

        self.create_timer(5.0, self._export_outputs)
        self.get_logger().info(
            f'PerceptionNode ready | camera={cam_topic} | map={map_file or "none"} | '
            f'snapshot={snapshot_file or "none"}'
        )

    def _on_pose(self, msg: PoseStamped) -> None:
        self.latest_pose = msg

    def _on_mission_status(self, msg: String) -> None:
        text = msg.data.strip()
        if text == 'SCAN_STARTED':
            self._evidence_selected = False
            self.frame_recorder.start()
            self.get_logger().info(
                f'Continuous evidence capture STARTED -> {self.frame_recorder.raw_dir}'
            )
        elif text == 'SCAN_COMPLETED':
            if self.frame_recorder.is_active:
                self.frame_recorder.stop()
                self.get_logger().info(
                    f'Continuous evidence capture STOPPED ({self.frame_recorder.frame_count} frames).'
                )
            if bool(self.get_parameter('auto_select_evidence_on_scan_end').value):
                self._run_evidence_selection()

    def _run_evidence_selection(self) -> None:
        if self._evidence_selected or self.frame_recorder.frame_count == 0:
            return
        self.frame_recorder.flush_manifest()
        summary = select_unique_code_evidence(
            frames_dir=self.frame_recorder.raw_dir,
            output_dir=self.frame_recorder.evidence_dir,
            detector=self.detector,
            manifest_path=self.frame_recorder.manifest_path,
        )
        self._evidence_selected = True
        self.get_logger().info(
            f'Evidence selection complete: {summary.total_unique_codes} unique codes '
            f'from {summary.total_frames_scanned} raw frames '
            f'({summary.distinct_source_frames_used} distinct source frames) -> {summary.selected_dir}'
        )

    def _current_pose_enu(self) -> Optional[PoseEnu]:
        if self.latest_pose is None:
            return None
        p = self.latest_pose.pose.position
        q = self.latest_pose.pose.orientation
        yaw_deg = math.degrees(quaternion_to_yaw_rad(q.x, q.y, q.z, q.w))
        return PoseEnu(east_m=float(p.x), north_m=float(p.y), alt_m=float(p.z), yaw_deg=yaw_deg)

    def _current_camera_model(self) -> CameraModel:
        return CameraModel(
            focal_length_px=float(self.get_parameter('focal_length_px').value),
            ground_elevation_m=float(self.get_parameter('ground_elevation_m').value),
            vehicle_height_m=float(self.get_parameter('vehicle_height_m').value),
        )

    def _record_unmapped(self, sighting: GeoreferencedSighting) -> SlotAssignmentRecord:
        existing = self._unmapped_records.get(sighting.raw_code)
        if existing is None or sighting.center_dist_px < existing.center_dist_px:
            count = (existing.sightings + 1) if existing is not None else 1
            rec = SlotAssignmentRecord(
                source_type=sighting.source_type,
                raw_code=sighting.raw_code,
                world_east_m=sighting.world_east_m,
                world_north_m=sighting.world_north_m,
                center_dist_px=sighting.center_dist_px,
                drone_alt_m=sighting.drone_alt_m,
                gsd_m_per_px=sighting.gsd_m_per_px,
                sightings=count,
                assigned_slot_id=None,
                assignment_reason='NO_MAP_LOADED',
                rtk_ok=sighting.rtk_ok,
            )
            self._unmapped_records[sighting.raw_code] = rec
            return rec
        existing.sightings += 1
        return existing

    def _draw_slot_overlays(
        self, frame: np.ndarray, pose: PoseEnu, camera: CameraModel
    ) -> None:
        if self.yard_map is None:
            return
        img_h, img_w = frame.shape[:2]
        for slot in self.yard_map.slots:
            pts = [
                project_enu_to_nadir_pixel(vertex, (img_w, img_h), pose, camera)
                for vertex in slot.polygon
            ]
            poly = np.array([[int(round(x)), int(round(y))] for x, y in pts], dtype=np.int32)
            cv2.polylines(frame, [poly], isClosed=True, color=(255, 190, 0), thickness=1)
            if slot.center is not None:
                cu, cv_y = project_enu_to_nadir_pixel(slot.center, (img_w, img_h), pose, camera)
                if 20.0 <= cu <= img_w - 20.0 and 20.0 <= cv_y <= img_h - 20.0:
                    self._scanned_slots.add(slot.slot_id)
                    cv2.putText(
                        frame,
                        slot.slot_id,
                        (int(cu) - 18, int(cv_y) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 220, 100),
                        1,
                    )

    def _on_image(self, msg: Image) -> None:
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        pose = self._current_pose_enu()
        # Save clean original frame before drawing debug overlays
        if self.frame_recorder.is_active:
            self.frame_recorder.capture(frame, pose_enu=pose)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_h, img_w = gray.shape[:2]
        camera = self._current_camera_model()

        if pose is not None:
            self._draw_slot_overlays(frame, pose, camera)

        detections = self.detector.detect(gray)
        now_iso = datetime.now(timezone.utc).isoformat()
        for det in detections:
            if det.corners:
                poly = np.array(
                    [[int(round(x)), int(round(y))] for x, y in det.corners], dtype=np.int32
                )
                cv2.polylines(frame, [poly], isClosed=True, color=(0, 255, 0), thickness=2)

            if pose is None:
                continue

            wx, wy, c_dist, gsd = project_nadir_pixel_to_enu(
                (det.center_u, det.center_v), (img_w, img_h), pose, camera
            )
            sighting = GeoreferencedSighting(
                source_type=det.source_type,
                raw_code=det.raw_code,
                world_east_m=wx,
                world_north_m=wy,
                center_dist_px=c_dist,
                drone_alt_m=pose.alt_m,
                gsd_m_per_px=gsd,
                rtk_ok=True,
                timestamp_utc=now_iso,
            )
            record = (
                self.assigner.ingest(sighting)
                if self.assigner is not None
                else self._record_unmapped(sighting)
            )
            slot_tag = record.assigned_slot_id or 'UNASSIGNED'
            label = f'{det.raw_code} [{slot_tag}] ({wx:.1f},{wy:.1f})'
            cv2.putText(
                frame,
                label,
                (max(8, int(det.center_u) - 50), max(20, int(det.center_v) - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 255, 0),
                2,
            )

        out_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        out_msg.header = msg.header
        self.debug_pub.publish(out_msg)

    def _export_outputs(self) -> None:
        records = (
            self.assigner.get_records()
            if self.assigner is not None
            else sorted(self._unmapped_records.values(), key=lambda r: r.raw_code)
        )
        if records:
            csv_path = str(self.get_parameter('output_csv').value)
            export_assignments_csv(records, csv_path, self.snapshot)

        if self.snapshot is not None:
            total_slots = len(self.yard_map.slots) if self.yard_map is not None else 0
            report = reconcile_inventory(
                snapshot=self.snapshot,
                assignments=records,
                total_slots=total_slots,
                scanned_slot_ids=self._scanned_slots,
            )
            report_path = str(self.get_parameter('reconciliation_output_json').value)
            atomic_write_json(report_path, report.model_dump())

    def destroy_node(self) -> None:
        if self.frame_recorder.is_active:
            self.frame_recorder.stop()
        if bool(self.get_parameter('auto_select_evidence_on_scan_end').value):
            self._run_evidence_selection()
        self._export_outputs()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = YardPerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
