#!/usr/bin/env bash
# One local physics trial with its own temporal, MoveIt and RGB-D observer processes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
export OPENARM_STUDY_CACHE=${OPENARM_STUDY_CACHE:-"${XDG_CACHE_HOME:-$HOME/.cache}/openarm-multimodal"}
export MAST3R_ROOT=${MAST3R_ROOT:-"$OPENARM_STUDY_CACHE/mast3r-python"}
export MAST3R_WEIGHTS=${MAST3R_WEIGHTS:-"$root/當前資料/active_risk_isaac/assets/local/weights/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"}
export DEMO_URDF=${DEMO_URDF:-"$HOME/openarm-demos/20261201-201708-tubt5d21/robot.urdf"}
if [[ -z ${ISAAC_ROBOT_USD:-} ]]; then
    shopt -s nullglob
    assets=("$root"/outputs/isaac_retail/usd/*/openarm_v10_bimanual.usd)
    (( ${#assets[@]} == 1 )) || { echo 'Set ISAAC_ROBOT_USD to one V10 bimanual USD' >&2; exit 2; }
    export ISAAC_ROBOT_USD=${assets[0]}
fi
[[ -s "$MAST3R_WEIGHTS" && -f "$MAST3R_ROOT/mast3r/model.py" && -s "$DEMO_URDF" && -s "$ISAAC_ROBOT_USD" ]] || {
    echo 'Missing simulation asset. Set MAST3R_ROOT, MAST3R_WEIGHTS, DEMO_URDF and ISAAC_ROBOT_USD as in MULTIMODAL.md' >&2; exit 2;
}
[[ ${ACCEPT_EULA:-} == Y ]] || { echo 'Set ACCEPT_EULA=Y when the Isaac Sim licence has been accepted' >&2; exit 2; }
if [[ -z ${TRIAL_OUTPUT:-} ]]; then
    mkdir -p "$root/outputs/three_bag_imitation"
    TRIAL_OUTPUT=$(mktemp -d "$root/outputs/three_bag_imitation/visual-XXXXXXXX")
fi
mkdir -p "$TRIAL_OUTPUT"
export TRIAL_OUTPUT=$(cd "$TRIAL_OUTPUT" && pwd)
export STUDY_EXCHANGE=$(mktemp -d "$TRIAL_OUTPUT/temporal-XXXXXXXX")
log="$STUDY_EXCHANGE/worker.log"
python3 -u "$here/temporal_env.py" serve --exchange "$STUDY_EXCHANGE" >"$log" 2>&1 &
worker=$!
trap 'kill "$worker" 2>/dev/null || true; wait "$worker" 2>/dev/null || true' EXIT
for ((i=0; i<900; i++)); do
    grep -qx ready "$log" && break
    kill -0 "$worker" 2>/dev/null || { cat "$log" >&2; exit 1; }
    sleep 0.2
done
grep -qx ready "$log" || { echo "Temporal MASt3R startup timed out. See $log" >&2; exit 1; }
echo "Isaac Sim $TRIAL_OUTPUT"
backdrop=(--depth-backdrop)
for arg in "$@"; do
    if [[ $arg == --empty-scene-physics ]]; then backdrop=(); fi
done
bash "$here/run_planned.sh" --visual-servo --continuous-carry --motion-policy supported \
    --chunk-policy act --geometry-dir /exchange "${backdrop[@]}" "$@"
