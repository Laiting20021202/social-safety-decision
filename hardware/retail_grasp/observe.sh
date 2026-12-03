#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
mode=${1:?observe or ready}; shift
image=${OPENARM_OBSERVER_IMAGE:-laiting-openarm-safety:humble}
run=(docker run --rm --init --network host --cap-drop ALL --security-opt no-new-privileges -e ROS_DOMAIN_ID=4
     -e ROS_LOCALHOST_ONLY=0 -e PYTHONDONTWRITEBYTECODE=1 -v "$here:/trial:ro" -w /trial --entrypoint bash)
if [[ $mode == observe ]]; then
    if (( $# != 1 )) || [[ ! -f $1 ]]; then
        echo '用法：openarm-cod-test observe 已獨立驗證的胸口D415外參.json' >&2
        exit 2
    fi
    cal=$(realpath -- "$1")
    run+=(--name openarm-retail-rgbd-observer -v "$cal:/calibration.json:ro")
    program='exec python3 retail_observer.py --calibration /calibration.json'
else
    program='exec python3 scene_guard.py'
fi
exec "${run[@]}" "$image" -ec "source /opt/ros/humble/setup.bash; unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE; $program"
