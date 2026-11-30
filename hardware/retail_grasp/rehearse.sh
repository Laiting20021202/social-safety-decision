#!/usr/bin/env bash
# Executed on the CAN host in an isolated copy of the lab image, with no CAN links.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
image=$(docker inspect -f '{{.Image}}' openarm-dev)
workspace=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/root/openarm"}}{{.Source}}{{end}}{{end}}' openarm-dev)
mounts=()
for file in can_preflight.py host.py cycle.py trajectory_profile.py motion.py native.py native.launch.py route.py test_cycle.py viewer.py wire.py; do
    mounts+=(-v "$here/$file:/trial/$file:ro")
done
docker run --rm --init --network none --cap-drop ALL --security-opt no-new-privileges \
    -e ROS_LOCALHOST_ONLY=1 -e PYTHONDONTWRITEBYTECODE=1 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    -v "$workspace:/root/openarm:ro" "${mounts[@]}" --entrypoint /bin/bash "$image" -ec '
    source /root/openarm/environment.sh 189 >/dev/null
    test ! -e /sys/class/net/can0 && test ! -e /sys/class/net/can1
    python3 -m unittest discover -s /trial -p test_cycle.py
    ros2 launch /trial/native.launch.py arm_type:=v10 use_fake_hardware:=true robot_controller:=joint_trajectory_controller > /tmp/cod-launch.log 2>&1 &
    launch=$!
    trap "kill -INT $launch 2>/dev/null || true" EXIT
    python3 -u /trial/cycle.py rehearse || { tail -25 /tmp/cod-launch.log >&2; exit 1; }
'
