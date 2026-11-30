"""Use the installed lab launch and its spawners; display measured poses on the workstation."""
from pathlib import Path
import runpy

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg = Path(get_package_share_directory('openarm_bringup'))
    native = runpy.run_path(str(pkg / 'launch/openarm.bimanual.launch.py'))['generate_launch_description']()
    actions = [a for a in native.entities if not (isinstance(a, Node) and a.node_package == 'rviz2')]
    if len(actions) != len(native.entities) - 1:
        raise RuntimeError('installed bimanual launch changed; check its RViz node')
    return LaunchDescription(actions)
