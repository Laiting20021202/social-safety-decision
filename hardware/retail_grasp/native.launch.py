"""Use the installed lab launch and its spawners; display measured poses on the workstation."""
from pathlib import Path
import runpy

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import EmitEvent, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node


def generate_launch_description():
    pkg = Path(get_package_share_directory('openarm_bringup'))
    native = runpy.run_path(str(pkg / 'launch/openarm.bimanual.launch.py'))['generate_launch_description']()
    actions = [a for a in native.entities if not (isinstance(a, Node) and a.node_package == 'rviz2')]
    if len(actions) != len(native.entities) - 1:
        raise RuntimeError('installed bimanual launch changed; check its RViz node')
    def is_driver(action):
        return (isinstance(action, Node) and action.node_package == 'controller_manager'
                and action.node_executable == 'ros2_control_node')

    # The native launch creates the driver in an OpaqueFunction. Register before
    # it runs so even an early driver exit closes this launch's pending spawners.
    stop_on_driver_exit = RegisterEventHandler(OnProcessExit(
        target_action=is_driver, on_exit=[EmitEvent(event=Shutdown(reason='native controller exited'))]))
    return LaunchDescription([stop_on_driver_exit, *actions])
