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
elif [[ $mode == observe-visual ]]; then
    (( $# == 0 )) || exit 2
    config=${XDG_CONFIG_HOME:-$HOME/.config}/openarm/retail
    for camera in chest left; do
        if [[ ! -r $config/$camera.json ]]; then
            echo "找不到 $config/$camera.json。先在工作站執行 openarm-cod-test calibrate-camera both。" >&2
            exit 2
        fi
        run+=(-v "$config/$camera.json:/$camera.json:ro")
    done
    model=$(cd "$here/../../research/three_bag_imitation" && pwd)
    run+=(--name openarm-retail-rgbd-observer -v "$model:/pouch-model:ro"
          -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1)
    program='export PYTHONPATH="/pouch-model:${PYTHONPATH:-}"
             python3 retail_observer.py --calibration /chest.json & guard=$!
             python3 pouch_camera.py --chest /chest.json --left /left.json & bags=$!
             trap "kill $guard $bags 2>/dev/null || true" EXIT
             wait -n "$guard" "$bags"'
elif [[ $mode == check-visual ]]; then
    program='exec python3 shelf_feedback.py'
    if [[ $# == 1 && $1 == --shelf ]]; then program+=' --shelf'; elif (( $# )); then exit 2; fi
else
    program='exec python3 scene_guard.py'
fi
exec "${run[@]}" "$image" -ec "source /opt/ros/humble/setup.bash; unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE; $program"
