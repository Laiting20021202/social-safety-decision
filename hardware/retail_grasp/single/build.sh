#!/usr/bin/env bash
# Reuse the workstation's offline Python 3.10 dependencies. No models or user caches in the image.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
ctx=$(mktemp -d)
trap 'rm -rf -- "$ctx"' EXIT
cp "$here/Dockerfile" "$ctx"
python3 - "$ctx/deps" <<'PY'
import importlib.util, pathlib, shutil, sys
dest = pathlib.Path(sys.argv[1])
dest.mkdir()
for name in "einops huggingface_hub tqdm safetensors filelock fsspec yaml typing_extensions".split():
    spec = importlib.util.find_spec(name)
    if spec is None:
        raise SystemExit(f"missing Python dependency {name}")
    path = pathlib.Path(spec.origin)
    if spec.submodule_search_locations:
        shutil.copytree(path.parent, dest/name, ignore=shutil.ignore_patterns("__pycache__"))
    else:
        shutil.copyfile(path, dest/path.name)
PY
docker build --network=none --pull=false -t openarm-single-temporal:local "$ctx"
