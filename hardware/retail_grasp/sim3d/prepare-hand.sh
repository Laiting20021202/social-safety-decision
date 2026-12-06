#!/usr/bin/env bash
# Download the existing study asset and compile its skinning pose cache.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
site=${OPENARM_SIM_SITE:-$(cd "$here/../../.." && pwd)}
cache=${SIM_HAND_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/openarm-libhand-rig}
mkdir -p "$cache"
cd "$cache"
if [[ ! -f libhand-0.9.tar.gz ]]; then
    curl -fL --retry 2 --max-time 90 https://libhand.org/files/libhand-0.9.tar.gz -o archive.tmp
    mv -- archive.tmp libhand-0.9.tar.gz
fi
printf '%s  %s\n' dad21d2cf170652368bacd584422fe5b4d52f349c6f411d2b546904bfd25d671 libhand-0.9.tar.gz | sha256sum --check >&2
if command -v OgreXMLConverter >/dev/null; then
    converter=$(command -v OgreXMLConverter)
else
    if [[ ! -x local/usr/bin/OgreXMLConverter ]]; then
        apt-get download ogre-1.9-tools libogre-1.9.0v5 >&2
        for deb in ogre-1.9-tools_*.deb libogre-1.9.0v5_*.deb; do
            dpkg-deb -x "$deb" local
        done
    fi
    converter="$PWD/local/usr/bin/OgreXMLConverter"
    export LD_LIBRARY_PATH="$PWD/local/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi
asset=libhand-0.9/hand_model/ogre
tar -xzf libhand-0.9.tar.gz "$asset/hand.mesh" "$asset/hand.skeleton"
"$converter" "$asset/hand.mesh" hand.mesh.xml >&2
"$converter" "$asset/hand.skeleton" hand.skeleton.xml >&2
OPENBLAS_NUM_THREADS=1 python3 "$here/hand_asset.py" "$PWD" "$site/src/openarm_sim/scripts" "$PWD/rig.next.npz"
mv -- rig.next.npz rig.npz
printf '%s\n' "$PWD/rig.npz"
