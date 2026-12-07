#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
folder=$(realpath -- "${1:?provide a single-pouch planning folder}")
test -s "$folder/plan.json"
shift
[[ $# == 0 || ( $# == 1 && $1 == --obstacle ) ]] || exit 2
exec docker run --rm --init --network none --cap-drop ALL --security-opt no-new-privileges \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e ROS_LOCALHOST_ONLY=1 -e PYTHONDONTWRITEBYTECODE=1 -e OPENBLAS_NUM_THREADS=1 \
    -v "$here/..:/task:ro" -v "$folder:/scan:ro" --entrypoint bash laiting-openarm-test:humble \
    -ec 'source /root/openarm/environment.sh 189 >/dev/null; unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE; exec python3 -u /task/single/left_rehearsal.py "$@"' left "$@"
