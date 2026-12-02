#!/usr/bin/env bash
# Run once on the CAN host. stdin stays connected to the operator's heartbeat.
set -u
cd -- "$(dirname -- "$0")" || exit 1
(set -C; : > nuc-events.log) || exit 1
operator_input() {
    local token status
    while [[ ! -e stop-requested ]]; do
        if IFS= read -r -t .15 token; then
            printf '%s\n' "$token" || return
        else
            status=$?
            (( status > 128 )) || return
        fi
    done
    printf 'STOP\n'
}
operator_input | python3 -u "$PWD/host.py" "$@" 2>&1 | tee -p -a nuc-events.log
status=("${PIPESTATUS[@]}")
printf '%s\n' "${status[1]}" > host-exit.tmp && mv -- host-exit.tmp host-exit || exit 1
if (( status[1] )); then exit "${status[1]}"; fi
exit "${status[2]}"
