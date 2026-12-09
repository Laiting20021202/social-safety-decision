#!/usr/bin/env bash
# Optional read-only GUI, completely independent of the hardware heartbeat.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")/.." && pwd)
folder=$(realpath -- "$1")
unit=openarm-active-pouch-map.service
if [[ ${2:-} == --labels ]]; then
    # Only follow our still-running viewer for this exact trial. No relay or driver.
    [[ -f $folder/hand-display ]] || exit 1
    systemctl --user is-active --quiet "$unit" || exit 1
    existing=$(systemctl --user show "$unit" -p ExecStart --value)
    [[ $existing == *"$here/single-pouch rviz $folder --live-rgb --active-run "* ]] || exit 1
    exec systemd-run --user --quiet --collect --unit=openarm-observe-labels \
        --property="BindsTo=$unit" --property="After=$unit" \
        --property=Restart=on-failure --property=RestartSec=5s \
        --property=StartLimitIntervalSec=120s --property=StartLimitBurst=3 \
        --working-directory="$here" /usr/bin/python3 -u "$here/single/hand_watch.py" --preview "$folder"
fi
if systemctl --user is-active --quiet "$unit"; then
    # Only replace the viewer started by this launcher.
    existing=$(systemctl --user show "$unit" -p ExecStart --value)
    [[ $existing == *" active-view "*"/hardware/retail_grasp/single-pouch rviz "* &&
       $existing == *" --live-rgb --active-run "* ]] || exit 1
    systemctl --user stop "$unit"
    # BindsTo preview cleanup may outlive the viewer by a few milliseconds.
    for _ in {1..40}; do
        [[ $(systemctl --user show "$unit" -p LoadState --value) == not-found ]] && break
        sleep 0.1
    done
fi
# The RGB-only fixed route needs the GPU for its own veto worker.
if [[ ${2:-} == --retire ]]; then exit 0; fi
backend=$(python3 "$here/single/inference.py")
systemd-run --user --quiet --collect --unit="$unit" --working-directory="$here" \
    --setenv="OPENARM_TEMPORAL_BACKEND=$backend" \
    /bin/bash -c 'source /opt/ros/humble/setup.bash; exec "$@"' active-view \
    "$here/single-pouch" rviz "$folder" --live-rgb --active-run

if [[ ${2:-} == --require-rviz ]]; then
    for _ in {1..100}; do
        systemctl --user is-active --quiet "$unit" || break
        if [[ -f $folder/rviz-ready ]]; then exit 0; fi
        sleep .15
    done
    echo 'RViz 未就緒。' >&2
    exit 1
fi
