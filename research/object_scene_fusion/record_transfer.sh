#!/usr/bin/env bash
# Local Isaac + Thor model. This entry never invokes the NUC or its driver.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
: "${OPENARM_SIM_SITE:?Set the Isaac asset workspace}"
: "${SIM_HAND_RIG:?Set the LibHand pose cache}"
: "${SIM_WRIST_MOUNT:?Set the SIMULATED hand-to-camera transform}"
: "${ACCEPT_EULA:?Use the configured Isaac environment}"
scene=${1:?clear, single-reach or reach}
clock=${2:?original or immediate}
out=${3:?New evidence directory}
case "$scene" in clear|single-reach|reach) ;; *) exit 2 ;; esac
case "$clock" in original|immediate) ;; *) exit 2 ;; esac
# Freeze the running shell itself as well as the Python loaded later by Kit.
if [[ ${4:-} != --frozen ]]; then
  commit=$(git -C "$root" rev-parse HEAD)
  paths=(hardware/retail_grasp hardware/hand_guided research/object_scene_fusion)
  git -C "$root" diff --quiet "$commit" -- "${paths[@]}" || {
    echo "Commit scoped changes before recording" >&2
    exit 2
  }
  mkdir "$out"
  out=$(realpath "$out")
  mkdir "$out/source"
  git -C "$root" archive "$commit" "${paths[@]}" | tar -x -C "$out/source"
  echo "$commit" > "$out/source/REVISION"
  exec bash "$out/source/research/object_scene_fusion/record_transfer.sh" "$scene" "$clock" "$out" --frozen
fi
[[ -s "$root/REVISION" && ! -e "$out/protocol.log" ]]
out=$(realpath "$out")
export SIM_OUTPUT_ROOT="$out/$scene" SIM_HAND_SCENARIO="$scene" SIM_REBUILD_CLOCK="$clock"
export OPENBLAS_NUM_THREADS=1
unset SIM_TRACKING SIM_HAND_REQUIRE_LIVE_TIMING
grasp="$root/hardware/retail_grasp"
(
  cd "$root"
  cat REVISION
  date -Iseconds
  echo "$scene $clock 83911 3"
  sha256sum "$SIM_HAND_RIG" "$SIM_WRIST_MOUNT" "$OPENARM_SIM_SITE/research/three_bag_imitation/isaac_trial.py" "$grasp"/sim3d/{isaac.py,run.sh}
  docker image inspect social-safety-decision-isaac:4.5.0 --format '{{.Id}}'
) > "$out/protocol.log"
rc=0
"$grasp/sim3d/run.sh" 3 83911 hand-route > "$out/$scene.log" 2>&1 || rc=$?
echo "$scene exit=$rc" >> "$out/protocol.log"
date -Iseconds >> "$out/protocol.log"
runs=("$SIM_OUTPUT_ROOT"/83911-3x-*)
[[ ${#runs[@]} == 1 && -s ${runs[0]}/summary.json ]] || { echo "Incomplete Isaac output" >&2; exit 2; }
mesh=${OPENARM_DESCRIPTION_ROOT:-"$OPENARM_SIM_SITE/.openarm-vendor/nuc-v10-description"}
python3 "$here/route_audit.py" "${runs[0]}" "$mesh" "$out/$scene.csv" > "$out/$scene.json"
python3 "$here/route_video.py" "${runs[0]}" "$out/$scene.csv" "$out/$scene.mp4"
for video in "${runs[0]}"/seed-*-raw.mp4 "$out/$scene.mp4"; do
  ffmpeg -v error -xerror -i "$video" -f null -
  ffprobe -v error -count_frames -select_streams v:0 \
    -show_entries stream=width,height,duration,r_frame_rate,nb_read_frames -of json "$video"
done > "$out/$scene.media"
python3 "$here/transfer_summary.py" "$SIM_OUTPUT_ROOT" > "$out/transfer.json"
(cd "$out"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
exit "$rc"
