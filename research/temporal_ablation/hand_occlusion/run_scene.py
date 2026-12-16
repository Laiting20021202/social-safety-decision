"""Launch a strictly local Isaac device through the recorded Humble trial runner."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from instrument import PIN


def run(tree, site, out, name, screen, scenario):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the isolated Isaac trial")
    if (out / "live" / name).exists() or (out / "scratch" / name).exists():
        raise FileExistsError("Select a new trial name to preserve earlier runs")
    assert os.environ.get("ROS_LOCALHOST_ONLY") == "1" and os.environ.get("ROS_DOMAIN_ID") == "198"
    assert (
        subprocess.check_output(["git", "-C", tree, "rev-parse", "HEAD"], text=True).strip() == PIN
    )
    assert name.isidentifier() and not name.startswith("_")
    folder = tree / "hardware/retail_grasp"
    code = folder / "sim3d"
    assert (code / "occlusion_device.py").read_bytes() == Path(__file__).with_name(
        "occlusion_device.py"
    ).read_bytes()
    sys.path.insert(0, str(tree / "research/field_reliability"))
    import run_isaac_hand_trials as runner

    original = runner.rviz_window

    def poll_window():
        try:
            return original()
        except subprocess.CalledProcessError as exc:
            if exc.cmd[0] not in ("xwininfo", "xprop"):
                raise
            print(f"Transient window query failed: {exc}", flush=True)
            return None

    runner.rviz_window = poll_window
    settings = dict(
        id=name,
        side="left" if scenario == "outside" else "right",
        condition="outside" if scenario == "outside" else "inside",
        hand_speed_scale=2.0,
        arm_speed_scale=1.5,
        trigger_x_m=0.100,
        video=True,
        screen=screen,
        dual_reach=scenario == "dual",
    )
    files = [
        code / f
        for f in (
            "grasp_device.py",
            "x9_visitor.py",
            "occlusion_device.py",
            "temporal_pair.py",
            "hand_voxels.py",
            "hand_rays.py",
        )
    ]
    files.extend(
        [
            folder / "grasp_test.py",
            folder / "grasp_cloud.py",
            folder / "active/sweep.py",
            folder / "active/hand_voxel_gate.py",
            site / "results/motion_architecture/details/temporal-mast3r-runtime-reference.png",
        ]
    )
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert (
        hashes[files[-1].name] == "3f30c551dfaaec4b61a5973e14ec304a57ff244841cb2ce782798f1f4c62b2c1"
    )
    assert shutil.disk_usage(out).free > 5 * 1024**3
    for directory in ("live", "scratch", "qa"):
        (out / directory).mkdir(exist_ok=True)
    (out / "qa" / f"{name}-sources.json").write_text(
        json.dumps(
            dict(commit=PIN, hashes=hashes, settings=settings, domain=198, localhost=True), indent=2
        )
    )
    result = runner.run_one(settings, out / "scratch" / name, out / "live" / name, site)
    if result["missing_topics"] or result["interrupted"]:
        raise RuntimeError(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for d in ("tree", "site", "out"):
        p.add_argument(d, type=Path)
    p.add_argument("name")
    p.add_argument("screen", choices=("clear", "late", "partial", "early", "chest"))
    p.add_argument("scenario", choices=("dual", "inside", "outside"))
    run(**vars(p.parse_args()))
