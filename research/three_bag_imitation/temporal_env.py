"""Run the local temporal MASt3R models using hash-verified assets.

Check validates the installation, recordings encodes demonstration files, and
serve handles the simulator RGB-D exchange. Fused reads chest and fixed-left
RGB-D in ROS for the workstation visualizer using the thin-pair head.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def python_tree(root):
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(f.relative_to(root).as_posix().encode()+b"\0")
        h.update(bytes.fromhex(digest(f)))
    return h.hexdigest()


def prepare(archive, manifest, cache):
    if digest(archive) != manifest["runtime_sha256"]:
        raise ValueError("The bundled thin-chest runtime digest differs from the manifest")
    target = cache/manifest["runtime_sha256"]
    cache.mkdir(parents=True, exist_ok=True)
    with (cache/"temporal-extract.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=cache) as staging:
                stage = Path(staging)/"runtime"
                with zipfile.ZipFile(archive) as bundle:
                    if sorted(bundle.namelist()) != sorted(manifest["temporal_files"]):
                        raise ValueError("Unexpected files in the runtime archive")
                    for name in bundle.namelist():
                        if Path(name).is_absolute() or ".." in Path(name).parts:
                            raise ValueError("Non-local path in the runtime archive")
                    bundle.extractall(stage)
                stage.rename(target)
        for name, expected in manifest["temporal_files"].items():
            if digest(target/name) != expected:
                raise ValueError(f"Cached runtime file differs from its digest: {target/name}")
    return target


def required_folder(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Set {name}. See MULTIMODAL.md for the source and layout")
    return Path(value).expanduser().resolve()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["check", "serve", "recordings", "fused"])
    args, extra = p.parse_known_args()
    assets = Path(__file__).resolve().parents[2]/"results/three_bag_imitation"
    manifest = json.loads((assets/"temporal-runtime.json").read_text())
    mast = required_folder("MAST3R_ROOT")
    weights = required_folder("MAST3R_WEIGHTS")
    cache = required_folder("OPENARM_STUDY_CACHE")
    if not (mast/"mast3r/model.py").is_file() or python_tree(mast) != manifest["python_tree_sha256"]:
        raise ValueError("MASt3R Python sources differ from the pinned vendor tree")
    if not weights.is_file() or digest(weights) != manifest["backbone_sha256"]:
        raise ValueError("Provide the licensed ViTLarge BaseDecoder 512 metric checkpoint matching temporal-runtime.json")
    runtime = prepare(assets/"thin-chest-runtime.zip", manifest, cache)
    env = os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join(map(str, (mast, mast/"dust3r", runtime/"src"))),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if args.mode == "fused":
        root = assets.parents[1]
        here = root/"hardware/retail_grasp"
        env["PYTHONPATH"] = os.pathsep.join([env["PYTHONPATH"], str(here), str(Path(__file__).parent),
                    str(root/"src/realtime_3d_safety_decision"), os.environ.get("PYTHONPATH","")])
        cmd = [sys.executable, "-u", str(here/"fused_view.py"), "--runtime", str(runtime),
               "--backbone", str(weights), "--head", str(assets/"thin-pair.pt"),
               "--scratch", str(cache/"thin-pair-head"), *extra]
        os.execve(sys.executable, cmd, env)
    if args.mode == "check":
        if extra:
            p.error("check takes no additional arguments")
        probe = ("import torch, cv2, scipy, live; "
                 "assert torch.cuda.is_available(), 'CUDA-capable PyTorch required'; "
                 "print('Verified thin-chest runtime, backbone, Python sources and GPU:', "
                 "torch.__version__, torch.cuda.get_device_name())")
        subprocess.run([sys.executable, "-c", probe], check=True, env=env)
        return
    script = Path(__file__).with_name("study_temporal.py")
    cmd = [sys.executable, "-u", str(script), args.mode, "--temporal", str(runtime),
           "--backbone", str(weights), "--scratch", str(cache/"head"), *extra]
    os.execve(sys.executable, cmd, env)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
