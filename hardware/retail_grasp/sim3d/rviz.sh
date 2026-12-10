#!/usr/bin/env bash
# ROS 2 visualization only. No connection to the motor graph.
set -eo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
site=${OPENARM_SIM_SITE:-$(cd "$here/../../.." && pwd)}
export OPENARM_DESCRIPTION_ROOT=${OPENARM_DESCRIPTION_ROOT:-"$site/.openarm-vendor/nuc-v10-description"}
source /opt/ros/humble/setup.bash
unset CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE
export ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
# Separate publisher graphs when archived and live RViz windows coexist.
runtime=${XDG_RUNTIME_DIR:-/tmp}
for domain in ${OPENARM_RVIZ_DOMAIN:-198 199 200 201 202 203}; do
    exec 9>"$runtime/openarm-rviz-$domain.lock"
    if flock -n 9; then
        export ROS_DOMAIN_ID=$domain
        exec /usr/bin/python3 "$here/rviz_view.py" "$@"
    fi
done
echo "No free local OpenArm RViz domain" >&2
exit 1
