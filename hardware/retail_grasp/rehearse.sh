#!/usr/bin/env bash
# Workstation only. No host network, devices, CAN, or SSH.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
payload=${1:-package}
case "$payload" in package|empty) ;; *) exit 2 ;; esac
image=${OPENARM_TEST_IMAGE:-laiting-openarm-test:humble}
mounts=()
if [[ ${OPENARM_BACKEND:-project} == lab ]]; then
    image=$(docker inspect -f '{{.Image}}' openarm-dev)
    workspace=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/root/openarm"}}{{.Source}}{{end}}{{end}}' openarm-dev)
    if [[ -n $workspace ]]; then mounts+=(-v "$workspace:/root/openarm:ro"); fi
fi
data=${XDG_STATE_HOME:-$HOME/.local/state}/openarm-cod-grasp
mkdir -p "$data"
run=$(mktemp -d "$data/rehearse-$(date +%Y%m%d-%H%M%S)-XXXXXXXX")
chmod 2770 "$run"
echo "工作站離線演練紀錄 $run"
if [[ ${OPENARM_ROUTE:-} == active ]]; then
    python3 "$here/active/prepare.py" "$run/active-data" --mock
    chmod 2770 "$run/active-data"
    chmod 640 "$run/active-data/robot.srdf"
fi
docker run --rm --init --user "0:$(id -g)" --network none --cap-drop ALL --security-opt no-new-privileges \
    -e ROS_LOCALHOST_ONLY=1 -e PYTHONDONTWRITEBYTECODE=1 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    -e OPENARM_METRIC_REHEARSAL="${OPENARM_METRIC_REHEARSAL:-0}" \
    -v "$run:/trial-log:rw" -e OPENARM_TRACKING_FILE=/trial-log/tracking.jsonl -e PYTHONPATH=/workspace/.agents/skills/openarm-can-diagnostics/scripts -e OPENARM_ROUTE="${OPENARM_ROUTE:-legacy}" -e OPENARM_PAYLOAD="$payload" -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -v "$here:/workspace/hardware/retail_grasp:ro" \
    -v "$root/.agents/skills/openarm-can-diagnostics/scripts:/workspace/.agents/skills/openarm-can-diagnostics/scripts:ro" "${mounts[@]}" \
    --workdir /workspace/hardware/retail_grasp --entrypoint /bin/bash "$image" -ec '
    source /root/openarm/environment.sh 189 >/dev/null
    test ! -e /sys/class/net/can0 && test ! -e /sys/class/net/can1
    python3 image/verify_runtime.py
    env -u OPENARM_ROUTE python3 -m unittest discover -s . -p "test_*.py"
    ros2 launch "$PWD/native.launch.py" arm_type:=v10 use_fake_hardware:=true robot_controller:=joint_trajectory_controller > /tmp/cod-launch.log 2>&1 &
    launch=$!
    trap "kill -INT $launch 2>/dev/null || true" EXIT
    python3 -u cycle.py rehearse --payload "$OPENARM_PAYLOAD" || { tail -25 /tmp/cod-launch.log >&2; exit 1; }
' 2>&1 | tee "$run/events.log"
