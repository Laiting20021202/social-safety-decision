#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
: "${DEMO_URDF:?Set the demonstration URDF used by Isaac}"
description=${DEMO_DESCRIPTION:-"$root/.openarm-vendor/nuc-v10-description"}
[[ -d "$description/meshes" && -f "$DEMO_URDF" ]] || { echo 'Set DEMO_DESCRIPTION and DEMO_URDF to the V10 assets' >&2; exit 2; }
if [[ -z "${TRIAL_OUTPUT:-}" ]]; then
    mkdir -p "$root/outputs/three_bag_imitation"
    TRIAL_OUTPUT=$(mktemp -d "$root/outputs/three_bag_imitation/planned-XXXXXXXX")
fi
mkdir -p "$TRIAL_OUTPUT"
export TRIAL_OUTPUT=$(cd "$TRIAL_OUTPUT" && pwd)
channel=$(mktemp -d "$TRIAL_OUTPUT/planner-XXXXXXXX")
planner=$(docker run -d --rm --init --network none --user "$(id -u):$(id -g)" \
    --cap-drop ALL --security-opt no-new-privileges -e HOME=/tmp -e ROS_DOMAIN_ID=189 \
    -v "$DEMO_URDF:/site.urdf:ro" -v "$description:/opt/right-curl/share/openarm_description:ro" \
    -v "$channel:/channel" -v "$here:/task:ro" \
    -v "${TRAINED_DIR:-$root/results/three_bag_imitation}/fixture.json:/fixture.json:ro" \
    --entrypoint bash laiting-isaac-verified-control:humble /opt/right-curl/app/env.sh bash -ec \
    'ros2 launch /task/stocking_moveit.launch.py >/channel/move_group.log 2>&1 & exec python3 -u /task/stocking_scene.py >/channel/server.log 2>&1')
trap 'docker stop -t 2 "$planner" >/dev/null 2>&1 || true' EXIT
for ((i=0; i<300; i++)); do
    [[ -e "$channel/ready" ]] && break
    sleep 0.1
done
[[ -e "$channel/ready" ]] || { echo "MoveIt unavailable. See $channel/move_group.log" >&2; exit 1; }
if [[ ${1:-} == --check-withdrawal ]]; then
    python3 "$here/check_visual_detour.py" "$channel" "$root/hardware/retail_grasp/taught-route.json" "$TRIAL_OUTPUT"
elif [[ ${1:-} == --check-planner ]]; then
    python3 "$here/check_stocking_planner.py" "$channel" "$root/hardware/retail_grasp/taught-route.json" "$TRIAL_OUTPUT"
else
    PYTHONPATH="$root/src/realtime_3d_safety_decision:$root/hardware/retail_grasp" OPENBLAS_NUM_THREADS=1 \
        python3 -u "$here/stocking_watch.py" "$channel" >"$channel/hand-observer.log" 2>&1 &
    watcher=$!
    trap 'kill "$watcher" 2>/dev/null || true; wait "$watcher" 2>/dev/null || true; docker stop -t 2 "$planner" >/dev/null 2>&1 || true' EXIT
    for ((i=0; i<300; i++)); do
        [[ -e "$channel/watch-ready" ]] && break
        kill -0 "$watcher" 2>/dev/null || { cat "$channel/hand-observer.log" >&2; exit 1; }
        sleep .1
    done
    [[ -e "$channel/watch-ready" ]] || { echo "Hand observer unavailable" >&2; exit 1; }
    bash "$here/simulate.sh" --planner-dir "/out/$(basename "$channel")" "$@"
fi
