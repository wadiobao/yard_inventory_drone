"""Launch both yard perception and pre-mapped autonomous mission nodes."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory('yard_inventory_drone')
    default_params = os.path.join(pkg_share, 'config', 'yard_params.yaml')
    default_map = os.path.join(pkg_share, 'worlds', 'yard_inventory_world.sdf')
    default_route = os.path.join(pkg_share, 'config', 'v0_sdf', 'flight_route_sdf.yaml')
    default_snapshot = os.path.join(pkg_share, 'config', 'v0_sdf', 'expected_snapshot_sdf.yaml')

    dry_run_arg = DeclareLaunchArgument(
        'dry_run',
        default_value='false',
        description='Run waypoint simulation without connecting to PX4.',
    )
    camera_topic_arg = DeclareLaunchArgument(
        'camera_topic',
        default_value='/camera/image_raw',
        description='ROS 2 camera image topic bridged from Gazebo or real drone.',
    )
    focal_length_arg = DeclareLaunchArgument(
        'focal_length_px',
        default_value='1100.0',
        description='Nadir camera focal length in pixels (use 540.0 for Gazebo x500_mono_cam_down).',
    )
    map_file_arg = DeclareLaunchArgument(
        'map_file',
        default_value=default_map,
        description='Preloaded YardMap file (.sdf, .yaml, or .json).',
    )
    route_file_arg = DeclareLaunchArgument(
        'route_file',
        default_value=default_route,
        description='Pre-drawn FlightRoute YAML/JSON file (empty string falls back to lawnmower grid).',
    )
    snapshot_file_arg = DeclareLaunchArgument(
        'snapshot_file',
        default_value=default_snapshot,
        description='Frozen GP ExpectedSnapshot YAML/JSON file for 6-state reconciliation.',
    )

    perception_node = Node(
        package='yard_inventory_drone',
        executable='perception_node',
        name='perception_node',
        output='screen',
        parameters=[
            default_params,
            {
                'camera_topic': LaunchConfiguration('camera_topic'),
                'focal_length_px': ParameterValue(
                    LaunchConfiguration('focal_length_px'), value_type=float
                ),
                'map_file': LaunchConfiguration('map_file'),
                'snapshot_file': LaunchConfiguration('snapshot_file'),
            },
        ],
    )

    mission_node = Node(
        package='yard_inventory_drone',
        executable='mission_node',
        name='mission_node',
        output='screen',
        parameters=[
            default_params,
            {
                'dry_run': LaunchConfiguration('dry_run'),
                'map_file': LaunchConfiguration('map_file'),
                'route_file': LaunchConfiguration('route_file'),
            },
        ],
    )

    return LaunchDescription(
        [
            dry_run_arg,
            camera_topic_arg,
            focal_length_arg,
            map_file_arg,
            route_file_arg,
            snapshot_file_arg,
            perception_node,
            mission_node,
        ]
    )
