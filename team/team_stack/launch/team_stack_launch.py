"""Starts the whole team stack: PF -> perception -> planner -> MPC (+ optional RViz).

  ros2 launch team_stack team_stack_launch.py map_dir:=<race_stack>/stack_master/maps/berlin

The simulator / race manager are started separately with the course's own commands.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('team_stack')
    params = os.path.join(share, 'config', 'team_params.yaml')
    default_map_dir = os.path.expanduser('~/forza_ws/race_stack/stack_master/maps/berlin')
    args = [
        DeclareLaunchArgument('map_dir', default_value=default_map_dir),
        DeclareLaunchArgument('map_name', default_value='berlin'),
        DeclareLaunchArgument('scan_topic', default_value='/scan'),
        DeclareLaunchArgument('odom_topic', default_value='/state_estimation/odom'),
        DeclareLaunchArgument('drive_topic', default_value='/drive'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
    ]
    common = {
        'map_dir': LaunchConfiguration('map_dir'),
        'map_name': LaunchConfiguration('map_name'),
        'use_sim_time': LaunchConfiguration('use_sim_time'),
    }
    nodes = [
        Node(package='team_stack', executable='pf_node', name='team_pf', output='screen',
             parameters=[params, common, {'scan_topic': LaunchConfiguration('scan_topic'),
                                          'odom_topic': LaunchConfiguration('odom_topic')}]),
        Node(package='team_stack', executable='perception_node', name='team_perception',
             output='screen',
             parameters=[params, common, {'scan_topic': LaunchConfiguration('scan_topic')}]),
        Node(package='team_stack', executable='planner_node', name='team_planner',
             output='screen', parameters=[params, common]),
        Node(package='team_stack', executable='control_node', name='team_control',
             output='screen',
             parameters=[params, {'use_sim_time': LaunchConfiguration('use_sim_time'),
                                  'drive_topic': LaunchConfiguration('drive_topic')}]),
        Node(package='rviz2', executable='rviz2', name='team_rviz',
             arguments=['-d', os.path.join(share, 'config', 'team_stack.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ]
    return LaunchDescription(args + nodes)
