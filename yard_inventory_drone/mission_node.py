"""ROS 2 Mission Node: executes a validated pre-drawn FlightRoute (or fallback grid) via PX4 MAVSDK."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import math
import threading
import time
from typing import List, Optional, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import String

from yard_inventory_drone.core.flight_logger import FlightLogRecorder
from yard_inventory_drone.core.geometry import enu_to_ned, yaw_to_quaternion
from yard_inventory_drone.core.io_loader import load_flight_route, load_yard_map
from yard_inventory_drone.core.models import FlightRoute, PoseEnu, YardMap
from yard_inventory_drone.core.route_validator import SafetyLimits, validate_route


@dataclass(frozen=True)
class MissionPlanItem:
    """Resolved navigation command in Local NED paired with speed and capture metadata."""

    wp_id: str
    north_m: float
    east_m: float
    down_m: float
    yaw_deg: float
    speed_mps: float
    action: str
    hover_sec: float


def generate_lawnmower_grid(
    width_m: float, length_m: float, lane_spacing_m: float, altitude_m: float
) -> List[Tuple[float, float, float]]:
    """Generate fallback local NED waypoints covering a rectangular yard when no route_file is given."""
    lanes = max(1, int(math.ceil(width_m / max(lane_spacing_m, 1.0))) + 1)
    waypoints: List[Tuple[float, float, float]] = []
    down = -abs(altitude_m)
    for i in range(lanes):
        east = min(i * lane_spacing_m, width_m)
        if i % 2 == 0:
            waypoints.append((0.0, east, down))
            waypoints.append((length_m, east, down))
        else:
            waypoints.append((length_m, east, down))
            waypoints.append((0.0, east, down))
    return waypoints


def build_mission_items_from_route(route: FlightRoute) -> List[MissionPlanItem]:
    """Convert a validated ENU FlightRoute into ordered PX4 NED mission commands."""
    items: List[MissionPlanItem] = []
    for wp in route.waypoints:
        alt_m = route.resolved_altitude(wp)
        north_m, east_m, down_m = enu_to_ned(wp.east_m, wp.north_m, alt_m)
        items.append(
            MissionPlanItem(
                wp_id=wp.wp_id,
                north_m=north_m,
                east_m=east_m,
                down_m=down_m,
                yaw_deg=wp.yaw_deg,
                speed_mps=route.resolved_speed(wp),
                action=wp.action,
                hover_sec=wp.hover_sec,
            )
        )
    return items


class YardMissionNode(Node):
    """Drives PX4 SITL or real Pixhawk along a pre-drawn route while logging flight telemetry."""

    def __init__(self) -> None:
        super().__init__('mission_node')

        self.declare_parameter('mavsdk_address', 'udpin://0.0.0.0:14540')
        self.declare_parameter('dry_run', False)
        self.declare_parameter('dry_run_time_scale', 0.2)
        self.declare_parameter('map_file', '')
        self.declare_parameter('route_file', '')
        self.declare_parameter('strict_route_validation', True)
        self.declare_parameter('flight_log_path', 'flight_log.json')
        self.declare_parameter('flight_altitude_m', 12.0)
        self.declare_parameter('cruise_speed_mps', 3.0)
        self.declare_parameter('yard_width_m', 30.0)
        self.declare_parameter('yard_length_m', 40.0)
        self.declare_parameter('lane_spacing_m', 10.0)
        self.declare_parameter('waypoint_tolerance_m', 1.0)
        self.declare_parameter('min_battery_percent', 25.0)

        self.status_pub = self.create_publisher(String, '/yard_inventory/mission_status', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/yard_inventory/drone_pose', 10)

        self._stop_event = threading.Event()
        self._recorder: Optional[FlightLogRecorder] = None
        self._worker = threading.Thread(target=self._run_async_loop, daemon=True)
        self._worker.start()

    def _publish_status(self, text: str) -> None:
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)
        self.get_logger().info(f'[MISSION] {text}')

    def _publish_pose_enu(self, east: float, north: float, up: float, yaw_deg: float) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = float(east)
        msg.pose.position.y = float(north)
        msg.pose.position.z = float(up)
        qx, qy, qz, qw = yaw_to_quaternion(math.radians(yaw_deg))
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        self.pose_pub.publish(msg)

    def _run_async_loop(self) -> None:
        asyncio.run(self._execute_mission())

    def _load_plan(self) -> Tuple[List[MissionPlanItem], float, FlightLogRecorder]:
        route_file = str(self.get_parameter('route_file').value).strip()
        map_file = str(self.get_parameter('map_file').value).strip()
        strict = bool(self.get_parameter('strict_route_validation').value)
        dry_run = bool(self.get_parameter('dry_run').value)
        mode = 'dry_run' if dry_run else 'px4_mavsdk'

        if route_file:
            route = load_flight_route(route_file)
            recorder = FlightLogRecorder(route.route_id, route.yard_id, execution_mode=mode)
            yard_map: Optional[YardMap] = load_yard_map(map_file) if map_file else None
            if yard_map is not None:
                validation = validate_route(yard_map, route, SafetyLimits())
                recorder.record_validation(validation)
                if not validation.is_valid and strict:
                    summary = '; '.join(v.message for v in validation.violations if v.severity == 'error')
                    recorder.record_incident('ROUTE_VALIDATION_FAILED', summary)
                    recorder.finalize('VALIDATION_FAILED')
                    raise ValueError(f'Pre-flight route validation failed: {summary}')
            items = build_mission_items_from_route(route)
            takeoff_alt = abs(items[0].down_m)
            self._publish_status(f'Loaded pre-drawn route "{route.route_id}" ({len(items)} waypoints).')
            return (items, takeoff_alt, recorder)

        alt = float(self.get_parameter('flight_altitude_m').value)
        speed = float(self.get_parameter('cruise_speed_mps').value)
        width = float(self.get_parameter('yard_width_m').value)
        length = float(self.get_parameter('yard_length_m').value)
        spacing = float(self.get_parameter('lane_spacing_m').value)

        grid = generate_lawnmower_grid(width, length, spacing, alt)
        items = [
            MissionPlanItem(
                wp_id=f'GRID-{idx:02d}',
                north_m=n,
                east_m=e,
                down_m=d,
                yaw_deg=0.0,
                speed_mps=speed,
                action='fly_through',
                hover_sec=0.0,
            )
            for idx, (n, e, d) in enumerate(grid, start=1)
        ]
        recorder = FlightLogRecorder('FALLBACK_LAWNMOWER', 'UNMAPPED_YARD', execution_mode=mode)
        self._publish_status(f'Generated fallback grid ({len(items)} waypoints at {alt:.1f}m).')
        return (items, alt, recorder)

    async def _run_dry_mission(
        self, items: List[MissionPlanItem], recorder: FlightLogRecorder
    ) -> None:
        scale = max(0.01, float(self.get_parameter('dry_run_time_scale').value))
        self._publish_status('Running in DRY_RUN mode (no PX4 connection required).')
        self._publish_status('SCAN_STARTED')
        battery_pct = 100.0
        prev_e, prev_n = 0.0, 0.0

        for idx, item in enumerate(items, start=1):
            if self._stop_event.is_set():
                recorder.finalize('ABORTED')
                return
            leg_dist = math.hypot(item.east_m - prev_e, item.north_m - prev_n)
            travel_sec = leg_dist / max(item.speed_mps, 0.5)
            await asyncio.sleep(min(2.0, travel_sec * scale))
            battery_pct = max(0.0, battery_pct - ((travel_sec + item.hover_sec) / 60.0) * 4.0)
            prev_e, prev_n = item.east_m, item.north_m

            pose = PoseEnu(
                east_m=item.east_m, north_m=item.north_m, alt_m=-item.down_m, yaw_deg=item.yaw_deg
            )
            self._publish_pose_enu(pose.east_m, pose.north_m, pose.alt_m, pose.yaw_deg)
            recorder.record_waypoint(item.wp_id, pose, battery_pct, item.action)
            recorder.record_telemetry(pose, battery_pct)
            self._publish_status(
                f'DRY_RUN {item.wp_id} ({idx}/{len(items)}): '
                f'E={pose.east_m:.1f}, N={pose.north_m:.1f}, Z={pose.alt_m:.1f}, yaw={pose.yaw_deg:.0f}'
            )
            if item.action == 'hover_capture' and item.hover_sec > 0.0:
                await asyncio.sleep(item.hover_sec * scale)

        self._publish_status('SCAN_COMPLETED')
        recorder.finalize('COMPLETED')
        self._publish_status('DRY_RUN completed.')

    async def _execute_mission(self) -> None:
        log_path = str(self.get_parameter('flight_log_path').value)
        try:
            items, takeoff_alt, recorder = self._load_plan()
            self._recorder = recorder
        except (FileNotFoundError, ValueError) as err:
            self._publish_status(f'MISSION_BLOCKED: {err}')
            if self._recorder is not None and log_path:
                self._recorder.save(log_path)
            return

        dry_run = bool(self.get_parameter('dry_run').value)
        if dry_run:
            try:
                await self._run_dry_mission(items, recorder)
            finally:
                if log_path:
                    recorder.save(log_path)
            return

        await self._run_px4_mission(items, takeoff_alt, recorder, log_path)

    async def _run_px4_mission(
        self,
        items: List[MissionPlanItem],
        takeoff_alt: float,
        recorder: FlightLogRecorder,
        log_path: str,
    ) -> None:
        try:
            from mavsdk import System
            from mavsdk.action import ActionError
            from mavsdk.offboard import OffboardError, PositionNedYaw
        except ImportError:
            self.get_logger().error(
                'MAVSDK is not installed. Run: leet-add pip mavsdk (or set dry_run:=true).'
            )
            recorder.record_incident('MAVSDK_MISSING', 'MAVSDK package not installed.')
            recorder.finalize('ABORTED')
            if log_path:
                recorder.save(log_path)
            return

        address = str(self.get_parameter('mavsdk_address').value)
        tol = float(self.get_parameter('waypoint_tolerance_m').value)
        min_bat = float(self.get_parameter('min_battery_percent').value)

        drone = System()
        self._publish_status(f'Connecting to PX4 at {address}...')
        await drone.connect(system_address=address)
        async for state in drone.core.connection_state():
            if state.is_connected:
                self._publish_status('PX4 connected.')
                break

        latest_ned = [0.0, 0.0, 0.0]
        latest_yaw_deg = [0.0]
        battery_pct = [100.0]
        last_pose_pub = [0.0]

        async def telemetry_position_task() -> None:
            async for pos_vel in drone.telemetry.position_velocity_ned():
                if self._stop_event.is_set():
                    break
                p = pos_vel.position
                latest_ned[0], latest_ned[1], latest_ned[2] = p.north_m, p.east_m, p.down_m
                now_mono = time.monotonic()
                if now_mono - last_pose_pub[0] >= 0.05:
                    last_pose_pub[0] = now_mono
                    self._publish_pose_enu(p.east_m, p.north_m, -p.down_m, latest_yaw_deg[0])

        async def telemetry_heading_task() -> None:
            async for euler in drone.telemetry.attitude_euler():
                if self._stop_event.is_set():
                    break
                latest_yaw_deg[0] = euler.yaw_deg

        async def telemetry_battery_task() -> None:
            async for bat in drone.telemetry.battery():
                if self._stop_event.is_set():
                    break
                battery_pct[0] = bat.remaining_percent * 100.0

        tasks = [
            asyncio.create_task(telemetry_position_task()),
            asyncio.create_task(telemetry_heading_task()),
            asyncio.create_task(telemetry_battery_task()),
        ]

        try:
            self._publish_status('Checking aircraft state & preflight readiness...')
            already_in_air = False
            async for in_air in drone.telemetry.in_air():
                already_in_air = bool(in_air)
                break

            if already_in_air:
                self._publish_status('Aircraft is already airborne; taking over directly in Offboard mode.')
            else:
                self._publish_status('Waiting for local position, home position, and armable status...')
                async for health in drone.telemetry.health():
                    if self._stop_event.is_set():
                        return
                    if health.is_local_position_ok and health.is_home_position_ok and health.is_armable:
                        break

                self._publish_status(f'Arming and taking off to {takeoff_alt:.1f}m...')
                await drone.action.set_takeoff_altitude(takeoff_alt)

                armed_ok = False
                for attempt in range(1, 6):
                    try:
                        await drone.action.arm()
                        armed_ok = True
                        break
                    except ActionError as err:
                        self._publish_status(
                            f'Arm attempt {attempt}/5 denied ({err._result.result}); retrying...'
                        )
                        await asyncio.sleep(1.5)

                if not armed_ok:
                    msg = 'Unable to arm PX4 after 5 attempts; check PX4 preflight logs in Terminal 1.'
                    self._publish_status(msg)
                    recorder.record_incident('ARM_DENIED', msg, battery_pct[0])
                    recorder.finalize('ABORTED')
                    return

                await drone.action.takeoff()
                # Wait until the aircraft climbs near target altitude (bounded at 20s) before Offboard handoff
                for _ in range(100):
                    if self._stop_event.is_set() or abs(-latest_ned[2] - takeoff_alt) <= 1.5:
                        break
                    await asyncio.sleep(0.2)

            await drone.offboard.set_position_ned(
                PositionNedYaw(latest_ned[0], latest_ned[1], -takeoff_alt, latest_yaw_deg[0])
            )
            try:
                await drone.offboard.start()
            except OffboardError as err:
                msg = f'Offboard start failed ({err._result.result}); landing safely.'
                self._publish_status(msg)
                recorder.record_incident('OFFBOARD_START_FAILED', msg, battery_pct[0])
                recorder.finalize('ABORTED')
                await drone.action.land()
                return

            active_speed: Optional[float] = None
            self._publish_status('SCAN_STARTED')
            for idx, item in enumerate(items, start=1):
                if self._stop_event.is_set():
                    self._publish_status('SCAN_COMPLETED')
                    recorder.finalize('ABORTED')
                    break
                if battery_pct[0] < min_bat:
                    msg = f'Low battery ({battery_pct[0]:.1f}% < {min_bat:.1f}%). Triggering RTL!'
                    self._publish_status(msg)
                    self._publish_status('SCAN_COMPLETED')
                    recorder.record_incident('LOW_BATTERY_RTL', msg, battery_pct[0])
                    recorder.finalize('LOW_BATTERY_RTL')
                    await drone.offboard.stop()
                    await drone.action.return_to_launch()
                    return

                if active_speed is None or abs(item.speed_mps - active_speed) > 0.05:
                    speed_setter = getattr(drone.action, 'set_current_speed', None)
                    if speed_setter is not None:
                        try:
                            await speed_setter(item.speed_mps)
                        except ActionError as err:
                            self.get_logger().warning(
                                f'PX4 rejected set_current_speed({item.speed_mps:.1f}): '
                                f'{err._result.result}; continuing with PX4 default cruise speed.'
                            )
                    active_speed = item.speed_mps

                self._publish_status(
                    f'Flying to {item.wp_id} ({idx}/{len(items)}): '
                    f'E={item.east_m:.1f}, N={item.north_m:.1f}, Z={-item.down_m:.1f}, yaw={item.yaw_deg:.0f}'
                )
                await drone.offboard.set_position_ned(
                    PositionNedYaw(item.north_m, item.east_m, item.down_m, item.yaw_deg)
                )

                while not self._stop_event.is_set():
                    dist = math.sqrt(
                        (latest_ned[0] - item.north_m) ** 2
                        + (latest_ned[1] - item.east_m) ** 2
                        + (latest_ned[2] - item.down_m) ** 2
                    )
                    if dist <= tol or battery_pct[0] < min_bat:
                        break
                    await asyncio.sleep(0.2)

                reached_pose = PoseEnu(
                    east_m=latest_ned[1],
                    north_m=latest_ned[0],
                    alt_m=-latest_ned[2],
                    yaw_deg=latest_yaw_deg[0],
                )
                recorder.record_waypoint(item.wp_id, reached_pose, battery_pct[0], item.action)
                recorder.record_telemetry(reached_pose, battery_pct[0])
                if item.action == 'hover_capture' and item.hover_sec > 0.0:
                    await asyncio.sleep(item.hover_sec)

            self._publish_status('SCAN_COMPLETED')
            self._publish_status('Pre-drawn route complete. Returning to launch (RTL)...')
            recorder.finalize('COMPLETED')
            await drone.offboard.stop()
            await drone.action.return_to_launch()
        finally:
            for t in tasks:
                t.cancel()
            if log_path:
                recorder.save(log_path)

    def destroy_node(self) -> None:
        self._stop_event.set()
        super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = YardMissionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
