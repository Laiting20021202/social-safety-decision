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
# Start a fresh Kit render context per learned scene. Recreating USD stages
# inside one process can invalidate the retained RGB-D render products in 4.5.
seeds=()
options=()
chunk=false
video=false
while (($#)); do
    case "$1" in
        --chunk-policy) chunk=true; options+=("$1" "$2"); shift 2 ;;
        --seeds)
            shift
            while (($#)) && [[ "$1" != --* ]]; do seeds+=("$1"); shift; done
            (( ${#seeds[@]} )) || { echo "--seeds needs a seed" >&2; exit 2; } ;;
        --video) video=true; shift ;;
        *) options+=("$1"); shift ;;
    esac
done
if "$chunk" && (( ${#seeds[@]} > 1 )); then
    for seed in "${seeds[@]}"; do
        video_arg=()
        if "$video"; then video_arg=(--video); video=false; fi
        TRIAL_OUTPUT="$out" bash "$0" "${options[@]}" "${video_arg[@]}" --seeds "$seed"
    done
    exit 0
fi
if "$video"; then options+=(--video); fi
if (( ${#seeds[@]} )); then options+=(--seeds "${seeds[@]}"); fi
set -- "${options[@]}"
exchange_mount=()
if [[ -n "${STUDY_EXCHANGE:-}" ]]; then
    [[ -d "$STUDY_EXCHANGE" ]]
    exchange_mount=(-v "$STUDY_EXCHANGE:/exchange")
fi
echo "Isaac Sim output $out"
marker=$(mktemp "$out/.rollout-start-XXXXXXXX")
trap 'rm -f -- "$marker"' EXIT
docker run --rm --init --network none --gpus all --shm-size=1g \
    -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -e NVIDIA_DRIVER_CAPABILITIES=all -e PYTHONUNBUFFERED=1 \
    "${exchange_mount[@]}" -e PYTHONPATH=/sim-code:/grasp:/curl -v "$root/hardware/isaac_curl:/curl:ro" -v "$root/hardware/retail_grasp:/grasp:ro" -v "$root/src/openarm_sim:/sim-code:ro" -e OPENBLAS_NUM_THREADS=1 -v "$here:/task:ro" -v "$(dirname "$ISAAC_ROBOT_USD"):/robot:ro" \
    -v "$DEMO_URDF:/recorded.urdf:ro" -v "$weights:/trained:ro" -v "$out:/out" \
    -v laiting-isaac-rtx-cache:/root/.cache -v laiting-isaac-kit-cache:/isaac-sim/kit/cache \
    social-safety-decision-isaac:4.5.0 bash -c 'cd /task && exec /isaac-sim/python.sh /task/isaac_trial.py "$@"' rollout \
    --asset "/robot/$(basename "$ISAAC_ROBOT_USD")" --urdf /recorded.urdf --model /trained/three-bag-bc.npz \
    --release-model /trained/release-calibration.json --fixture /trained/fixture.json --out /out "$@"


# Kit 4.5 can exit cleanly during extension teardown after a Python exception.
# Require a complete per-seed artifact, including an explicit hold/failure report.
fresh_report() { [[ -s "$1" && "$1" -nt "$marker" ]]; }
if [[ " ${options[*]} " == *" --standing-probe "* ]]; then
    fresh_report "$out/standing-probe.json"
elif [[ " ${options[*]} " == *" --visual-pose-bench "* ]]; then
    fresh_report "$out/visual-pose-bench.json"
elif [[ " ${options[*]} " == *" --effort-probe "* ]]; then
    fresh_report "$out/effort-probe.json"
elif [[ " ${options[*]} " == *" --sensor-probe "* ]]; then
    fresh_report "$out/sensor-probe.npz"
else
    for seed in "${seeds[@]:-21}"; do
        fresh_report "$out/seed-$seed.json" || { echo "Isaac returned without a new report for seed $seed" >&2; exit 1; }
    done
fi
