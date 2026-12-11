#!/usr/bin/env bash
# Build separately from the motion controller. Print only the prefix on stdout.
set -eo pipefail
source /opt/ros/humble/setup.bash
src="$(cd -- "$(dirname -- "$0")" && pwd)"
root="${XDG_CACHE_HOME:-$HOME/.cache}/openarm/shoulder-$(sha256sum "$src"/{CMakeLists.txt,package.xml,view.xml,shoulder.cpp} | sha256sum | cut -c1-16)"
if [[ ! -f "$root/install/share/openarm_shoulder_view/view.xml" || ! -s "$root/install/lib/libopenarm_shoulder_view.so" ]]; then
    cmake -S "$src" -B "$root/build" -DCMAKE_INSTALL_PREFIX="$root/install" >&2
    cmake --build "$root/build" --target install >&2
fi
printf '%s\n' "$root/install"
