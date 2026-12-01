#!/usr/bin/env bash
# Build a private overlay against the exact installed lab driver.
set -eo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
source /root/openarm/environment.sh "$(< "$here/ros-domain-id")" >/dev/null
pkg=/root/openarm/ros2_ws/src/openarm_ros2/openarm_hardware
expected=d02455ef5cd6ef026afaf27e220582dddfdbbbc78f93df73ec3741b485583585
actual=$(sha256sum "$pkg/src/v10_simple_hardware.cpp" | cut -d' ' -f1)
[[ $actual == "$expected" ]] || { echo "Installed driver changed: review measured-start.patch against $actual" >&2; exit 1; }
mkdir -p "$here/overlay"
cd "$here/overlay"
cp -rL "$pkg" src
patch --batch --fuzz=0 -p1 -d src < "$here/measured-start.patch"
colcon build --base-paths src --merge-install --packages-select openarm_hardware \
    --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
