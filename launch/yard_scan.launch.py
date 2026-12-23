"""Launch both yard perception and autonomous grid mission nodes."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = get_package_share_directory('yard_inventory_drone')
    default_params = os.path.join(pkg_share, 'config', 'yard_params.yaml')

    dry_run_arg = DeclareLaunchArgument(
        'dry_run',
        default_value='false',
        description='Run waypoint simulation without connecting to PX4.',
    )

    perception_node = Node(
        package='yard_inventory_drone',
        executable='perception_node',
        name='perception_node',
        output='screen',
        parameters=[default_params],
    )

    mission_node = Node(
        package='yard_inventory_drone',
        executable='mission_node',
        name='mission_node',
        output='screen',
        parameters=[default_params, {'dry_run': LaunchConfiguration('dry_run')}],
    )

    return LaunchDescription([dry_run_arg, perception_node, mission_node])
