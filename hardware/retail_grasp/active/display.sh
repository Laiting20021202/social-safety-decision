#!/usr/bin/env bash
# Optional read-only GUI, completely independent of the hardware heartbeat.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")/.." && pwd)
folder=$(realpath -- "$1")
unit=openarm-active-pouch-map.service
if systemctl --user is-active --quiet "$unit"; then
    # Only replace the viewer started by this launcher.
    existing=$(systemctl --user show "$unit" -p ExecStart --value)
    [[ $existing == *"$here/single-pouch"* && $existing == *"--active-run"* ]] || exit 1
    systemctl --user stop "$unit"
fi
systemd-run --user --quiet --collect --unit="$unit" --working-directory="$here" \
    /bin/bash -c 'source /opt/ros/humble/setup.bash; exec "$@"' active-view \
    "$here/single-pouch" rviz "$folder" --live-rgb --active-run
