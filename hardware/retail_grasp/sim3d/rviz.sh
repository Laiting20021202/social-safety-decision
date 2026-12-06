#!/usr/bin/env bash
# ROS 2 visualization only. No connection to the motor graph.
set -eo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
site=${OPENARM_SIM_SITE:-$(cd "$here/../../.." && pwd)}
export OPENARM_DESCRIPTION_ROOT=${OPENARM_DESCRIPTION_ROOT:-"$site/.openarm-vendor/nuc-v10-description"}
source /opt/ros/humble/setup.bash
unset CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=198 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
exec /usr/bin/python3 "$here/rviz_view.py" "$@"
