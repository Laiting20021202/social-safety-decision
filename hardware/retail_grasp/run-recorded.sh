#!/usr/bin/env bash
# Run once on the CAN host. stdin stays connected to the operator's heartbeat.
set -u
cd -- "$(dirname -- "$0")" || exit 1
(set -C; : > nuc-events.log) || exit 1
python3 -u "$PWD/host.py" "$@" 2>&1 | tee -p -a nuc-events.log
status=("${PIPESTATUS[@]}")
printf '%s\n' "${status[0]}" > host-exit.tmp && mv -- host-exit.tmp host-exit || exit 1
if (( status[0] )); then exit "${status[0]}"; fi
exit "${status[1]}"
