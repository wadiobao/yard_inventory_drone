"""ROS 2 Perception Node: detects AprilTags and projects nadir pixel coordinates to world ENU."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image


@dataclass
class VehicleRecord:
    """Best georeferenced sighting for one vehicle AprilTag (closest to optical center)."""

    tag_id: int
    world_x_e: float
    world_y_n: float
    center_dist_px: float
    drone_alt_m: float
    gsd_m_per_px: float
    sightings: int = 1


def quaternion_to_yaw_rad(x: float, y: float, z: float, w: float) -> float:
    """Extract yaw angle (radians) from a quaternion."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class YardPerceptionNode(Node):
    """Detects AprilTags on nadir drone imagery and exports georeferenced vehicle coordinates."""

    def __init__(self) -> None:
        super().__init__('perception_node')

        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('pose_topic', '/yard_inventory/drone_pose')
        self.declare_parameter('debug_image_topic', '/yard_inventory/debug_image')
        self.declare_parameter('apriltag_dict', 'DICT_APRILTAG_36h11')
        self.declare_parameter('focal_length_px', 1100.0)
        self.declare_parameter('ground_elevation_m', 0.0)
        self.declare_parameter('vehicle_height_m', 1.3)
        self.declare_parameter('output_csv', 'yard_inventory_results.csv')

        self.bridge = CvBridge()
        self.latest_pose: Optional[PoseStamped] = None
        self.records: Dict[int, VehicleRecord] = {}

        dict_name = str(self.get_parameter('apriltag_dict').value)
        aruco_dict_id = getattr(cv2.aruco, dict_name, cv2.aruco.DICT_APRILTAG_36h11)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_id)
        self.aruco_params = cv2.aruco.DetectorParameters()
        self.detector = (
            cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
            if hasattr(cv2.aruco, 'ArucoDetector')
            else None
        )

        cam_topic = str(self.get_parameter('camera_topic').value)
        pose_topic = str(self.get_parameter('pose_topic').value)
        dbg_topic = str(self.get_parameter('debug_image_topic').value)

        self.create_subscription(PoseStamped, pose_topic, self._on_pose, 10)
        self.create_subscription(Image, cam_topic, self._on_image, 10)
        self.debug_pub = self.create_publisher(Image, dbg_topic, 10)

        self.create_timer(5.0, self._export_csv)
        self.get_logger().info(
            f'PerceptionNode ready | camera={cam_topic} | pose={pose_topic} | dict={dict_name}'
        )

    def _on_pose(self, msg: PoseStamped) -> None:
        self.latest_pose = msg

    def _detect_tags(self, gray: np.ndarray):
        if self.detector is not None:
            return self.detector.detectMarkers(gray)
        return cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)

    def _project_nadir_pixel_to_enu(
        self, u: float, v: float, img_w: int, img_h: int
    ) -> Optional[tuple]:
        if self.latest_pose is None:
            return None

        p = self.latest_pose.pose.position
        q = self.latest_pose.pose.orientation
        yaw_rad = quaternion_to_yaw_rad(q.x, q.y, q.z, q.w)

        f_px = float(self.get_parameter('focal_length_px').value)
        z_ground = float(self.get_parameter('ground_elevation_m').value)
        h_car = float(self.get_parameter('vehicle_height_m').value)

        h_eff = max(0.5, float(p.z) - z_ground - h_car)
        gsd = h_eff / max(f_px, 1.0)

        u0 = img_w * 0.5
        v0 = img_h * 0.5
        dx_cam = (u - u0) * gsd
        dy_cam = (v0 - v) * gsd

        # Rotate camera frame into ENU world frame (yaw=0 -> North/+Y, clockwise -> East/+X)
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)
        world_x = float(p.x) + dx_cam * cos_y + dy_cam * sin_y
        world_y = float(p.y) - dx_cam * sin_y + dy_cam * cos_y
        center_dist = math.hypot(u - u0, v - v0)
        return world_x, world_y, center_dist, float(p.z), gsd

    def _on_image(self, msg: Image) -> None:
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_h, img_w = gray.shape[:2]

        corners, ids, _ = self._detect_tags(gray)
        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            for tag_corners, raw_id in zip(corners, ids.flatten()):
                tag_id = int(raw_id)
                pts = tag_corners.reshape((4, 2))
                u = float(np.mean(pts[:, 0]))
                v = float(np.mean(pts[:, 1]))

                proj = self._project_nadir_pixel_to_enu(u, v, img_w, img_h)
                if proj is None:
                    continue
                wx, wy, c_dist, alt_m, gsd = proj

                existing = self.records.get(tag_id)
                if existing is None:
                    self.records[tag_id] = VehicleRecord(
                        tag_id=tag_id,
                        world_x_e=wx,
                        world_y_n=wy,
                        center_dist_px=c_dist,
                        drone_alt_m=alt_m,
                        gsd_m_per_px=gsd,
                        sightings=1,
                    )
                    self.get_logger().info(
                        f'New vehicle tag={tag_id} -> E={wx:.2f}m, N={wy:.2f}m (GSD={gsd*100:.2f}cm/px)'
                    )
                else:
                    existing.sightings += 1
                    # Prefer sighting closest to optical center to minimize radial/parallax error
                    if c_dist < existing.center_dist_px:
                        existing.world_x_e = wx
                        existing.world_y_n = wy
                        existing.center_dist_px = c_dist
                        existing.drone_alt_m = alt_m
                        existing.gsd_m_per_px = gsd

                label = f'ID:{tag_id} ({wx:.1f},{wy:.1f})'
                cv2.putText(
                    frame,
                    label,
                    (int(u) - 40, max(20, int(v) - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

        out_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        out_msg.header = msg.header
        self.debug_pub.publish(out_msg)

    def _export_csv(self) -> None:
        if not self.records:
            return
        out_path = Path(str(self.get_parameter('output_csv').value))
        with out_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(
                ['tag_id', 'east_m', 'north_m', 'center_dist_px', 'drone_alt_m', 'gsd_cm_px', 'sightings']
            )
            for rec in sorted(self.records.values(), key=lambda r: r.tag_id):
                writer.writerow(
                    [
                        rec.tag_id,
                        f'{rec.world_x_e:.3f}',
                        f'{rec.world_y_n:.3f}',
                        f'{rec.center_dist_px:.1f}',
                        f'{rec.drone_alt_m:.2f}',
                        f'{rec.gsd_m_per_px * 100.0:.2f}',
                        rec.sightings,
                    ]
                )

    def destroy_node(self) -> None:
        self._export_csv()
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
