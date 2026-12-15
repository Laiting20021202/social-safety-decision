"""Launch only MoveIt, with execution disabled in the networkless planning container."""

import os
from pathlib import Path
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    folder = os.environ.get("OPENARM_MOVEIT_MODEL_DIR")
    urdf = Path(folder or "/scan") / "native.urdf"
    srdf = Path(folder) / "robot.srdf" if folder else Path("/opt/laiting/moveit/openarm_bimanual.srdf")
    return LaunchDescription(
        [
            Node(
                package="moveit_ros_move_group",
                executable="move_group",
                parameters=[
                    {
                        "robot_description": urdf.read_text(),
                        "robot_description_semantic": srdf.read_text(),
                        "planning_pipelines": ["ompl"],
                        "default_planning_pipeline": "ompl",
                        "ompl.planning_plugin": "ompl_interface/OMPLPlanner",
                        "ompl.request_adapters": "",
                        "ompl.planner_configs.RRTConnect.type": "geometric::RRTConnect",
                        "ompl.planner_configs.RRTConnectFine.type": "geometric::RRTConnect",
                        "ompl.planner_configs.RRTConnectFine.longest_valid_segment_fraction": 0.0004,
                        "ompl.left_arm.planner_configs": ["RRTConnect", "RRTConnectFine"],
                        "ompl.right_arm.planner_configs": ["RRTConnect", "RRTConnectFine"],
                        "allow_trajectory_execution": False,
                        # Humble lists these actions as default capabilities independently of the flag.
                        # https://github.com/moveit/moveit2/blob/humble/moveit_ros/move_group/src/move_group.cpp
                        "disable_capabilities": (
                            "move_group/MoveGroupExecuteTrajectoryAction move_group/MoveGroupMoveAction"
                        ),
                    }
                ],
            )
        ]
    )
