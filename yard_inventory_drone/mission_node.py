"""ROS 2 Mission Node: generates a boustrophedon yard scan grid and flies PX4 via MAVSDK."""

import asyncio
import math
import threading
from typing import List, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from std_msgs.msg import String


def generate_lawnmower_grid(
    width_m: float, length_m: float, lane_spacing_m: float, altitude_m: float
) -> List[Tuple[float, float, float]]:
    """Generate local NED waypoints (north, east, down) covering a rectangular yard."""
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


def yaw_to_quaternion(yaw_rad: float) -> Tuple[float, float, float, float]:
    """Convert yaw angle (radians) to (x, y, z, w) quaternion."""
    half = yaw_rad * 0.5
    return (0.0, 0.0, math.sin(half), math.cos(half))


class YardMissionNode(Node):
    """Drives PX4 SITL or a real Pixhawk through a yard grid while publishing live pose."""

    def __init__(self) -> None:
        super().__init__('mission_node')

        self.declare_parameter('mavsdk_address', 'udpin://0.0.0.0:14540')
        self.declare_parameter('dry_run', False)
        self.declare_parameter('flight_altitude_m', 15.0)
        self.declare_parameter('cruise_speed_mps', 3.0)
        self.declare_parameter('yard_width_m', 30.0)
        self.declare_parameter('yard_length_m', 40.0)
        self.declare_parameter('lane_spacing_m', 10.0)
        self.declare_parameter('waypoint_tolerance_m', 1.0)
        self.declare_parameter('min_battery_percent', 25.0)

        self.status_pub = self.create_publisher(String, '/yard_inventory/mission_status', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/yard_inventory/drone_pose', 10)

        self._stop_event = threading.Event()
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

    async def _execute_mission(self) -> None:
        alt = float(self.get_parameter('flight_altitude_m').value)
        width = float(self.get_parameter('yard_width_m').value)
        length = float(self.get_parameter('yard_length_m').value)
        spacing = float(self.get_parameter('lane_spacing_m').value)
        tol = float(self.get_parameter('waypoint_tolerance_m').value)
        min_bat = float(self.get_parameter('min_battery_percent').value)
        dry_run = bool(self.get_parameter('dry_run').value)
        address = str(self.get_parameter('mavsdk_address').value)

        waypoints = generate_lawnmower_grid(width, length, spacing, alt)
        self._publish_status(f'Generated {len(waypoints)} grid waypoints at {alt:.1f}m.')

        if dry_run:
            self._publish_status('Running in DRY_RUN mode (no PX4 connection required).')
            for idx, (north, east, down) in enumerate(waypoints, start=1):
                if self._stop_event.is_set():
                    break
                self._publish_pose_enu(east, north, -down, 0.0)
                self._publish_status(f'DRY_RUN waypoint {idx}/{len(waypoints)}: N={north:.1f}, E={east:.1f}, Z={-down:.1f}')
                await asyncio.sleep(1.5)
            self._publish_status('DRY_RUN completed.')
            return

        try:
            from mavsdk import System
            from mavsdk.offboard import OffboardError, PositionNedYaw
        except ImportError:
            self.get_logger().error(
                'MAVSDK is not installed. Run: leet-add pip mavsdk (or set dry_run:=true).'
            )
            return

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

        async def telemetry_position_task() -> None:
            async for pos_vel in drone.telemetry.position_velocity_ned():
                if self._stop_event.is_set():
                    break
                p = pos_vel.position
                latest_ned[0] = p.north_m
                latest_ned[1] = p.east_m
                latest_ned[2] = p.down_m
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
            self._publish_status('Waiting for local position estimate...')
            async for health in drone.telemetry.health():
                if health.is_local_position_ok and health.is_home_position_ok:
                    break

            self._publish_status('Arming and taking off...')
            await drone.action.set_takeoff_altitude(alt)
            await drone.action.arm()
            await drone.action.takeoff()
            await asyncio.sleep(6.0)

            await drone.offboard.set_position_ned(PositionNedYaw(0.0, 0.0, -alt, 0.0))
            try:
                await drone.offboard.start()
            except OffboardError as err:
                self._publish_status(f'Offboard start failed ({err._result.result}); landing safely.')
                await drone.action.land()
                return

            for idx, (north, east, down) in enumerate(waypoints, start=1):
                if self._stop_event.is_set():
                    break
                if battery_pct[0] < min_bat:
                    self._publish_status(
                        f'Low battery ({battery_pct[0]:.1f}% < {min_bat:.1f}%). Triggering RTL!'
                    )
                    await drone.offboard.stop()
                    await drone.action.return_to_launch()
                    return

                self._publish_status(
                    f'Flying to WP {idx}/{len(waypoints)} (N={north:.1f}, E={east:.1f}, Z={-down:.1f})'
                )
                await drone.offboard.set_position_ned(PositionNedYaw(north, east, down, 0.0))

                while not self._stop_event.is_set():
                    dist = math.sqrt(
                        (latest_ned[0] - north) ** 2
                        + (latest_ned[1] - east) ** 2
                        + (latest_ned[2] - down) ** 2
                    )
                    if dist <= tol:
                        break
                    if battery_pct[0] < min_bat:
                        break
                    await asyncio.sleep(0.2)

            self._publish_status('Grid scan complete. Returning to launch (RTL)...')
            await drone.offboard.stop()
            await drone.action.return_to_launch()
        finally:
            for t in tasks:
                t.cancel()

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
