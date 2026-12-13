#!/bin/bash
# Run inside the restored image without network or physical devices.
set -eo pipefail
source /opt/ros/humble/setup.bash
source /root/openarm/ros2_ws/install/setup.bash
set -u
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=164
printf 'ROS distro: %s\n' "$ROS_DISTRO"
python3 - <<'PY'
import ctypes
import importlib
from pathlib import Path
import subprocess
for module in ('rclpy', 'numpy'):
    loaded = importlib.import_module(module)
    print(module, getattr(loaded, '__version__', 'import OK'))
for package in ('openarm_hardware', 'openarm_bringup', 'openarm_description',
                'openarm_bimanual_moveit_config', 'realsense2_camera'):
    result = subprocess.check_output(['ros2', 'pkg', 'prefix', package], text=True).strip()
    print(package, result)
ctypes.CDLL('librealsense2.so')
drivers = list(Path('/root/openarm/ros2_ws/install').glob('**/lib/*openarm*hardware*.so'))
if not drivers:
    raise RuntimeError('Installed OpenArm hardware plugin missing')
for driver in drivers:
    ctypes.CDLL(str(driver))
    print('plugin loads:', driver)
print('ROS, native hardware plugin and RealSense library loaded; no hardware connection opened.')
PY
