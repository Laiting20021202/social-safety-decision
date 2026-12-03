"""Plan-only Humble MoveIt using the same V10 URDF as the simulated policy."""
from pathlib import Path

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    srdf = Path('/opt/laiting/moveit/openarm_bimanual.srdf').read_text()
    return LaunchDescription([Node(package='moveit_ros_move_group', executable='move_group',
        parameters=[{'robot_description': Path('/site.urdf').read_text(),
                     'robot_description_semantic': srdf,
                     'planning_pipelines': ['ompl'], 'default_planning_pipeline': 'ompl',
                     'ompl.planning_plugin': 'ompl_interface/OMPLPlanner',
                     'ompl.request_adapters': '',
                     'ompl.planner_configs.RRTConnect.type': 'geometric::RRTConnect',
                     'ompl.right_arm.planner_configs': ['RRTConnect'],
                     'allow_trajectory_execution': False}])])
