#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
: "${ISAAC_ROBOT_USD:?Set ISAAC_ROBOT_USD to the site V10 bimanual USD with its configuration directory}"
: "${DEMO_URDF:?Set DEMO_URDF to the robot.urdf stored with a complete demonstration}"
: "${ACCEPT_EULA:?Use the licensed workstation Isaac Sim 4.5.0 runtime}"
[[ "$ACCEPT_EULA" == Y ]]
if [[ -n "${TRIAL_OUTPUT:-}" ]]; then
    out="$TRIAL_OUTPUT"
else
    mkdir -p "$root/outputs/three_bag_imitation"
    out=$(mktemp -d "$root/outputs/three_bag_imitation/run-XXXXXXXX")
fi
weights=${TRAINED_DIR:-"$root/results/three_bag_imitation"}
mkdir -p "$out"
echo "Isaac Sim output $out"
docker run --rm --init --network none --gpus all --shm-size=1g \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -e NVIDIA_DRIVER_CAPABILITIES=all -e PYTHONUNBUFFERED=1 \
    -e PYTHONPATH=/sim-code:/grasp -v "$root/hardware/retail_grasp:/grasp:ro" -v "$root/src/openarm_sim:/sim-code:ro" -e OPENBLAS_NUM_THREADS=1 -v "$here:/task:ro" -v "$(dirname "$ISAAC_ROBOT_USD"):/robot:ro" \
    -v "$DEMO_URDF:/recorded.urdf:ro" -v "$weights:/trained:ro" -v "$out:/out" \
    -v laiting-isaac-rtx-cache:/root/.cache -v laiting-isaac-kit-cache:/isaac-sim/kit/cache \
    social-safety-decision-isaac:4.5.0 bash -c 'cd /task && exec /isaac-sim/python.sh /task/isaac_trial.py "$@"' rollout \
    --asset "/robot/$(basename "$ISAAC_ROBOT_USD")" --urdf /recorded.urdf --model /trained/three-bag-bc.npz \
    --release-model /trained/release-calibration.json --fixture /trained/fixture.json --out /out "$@"
