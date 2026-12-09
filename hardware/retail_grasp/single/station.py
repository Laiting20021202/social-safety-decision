"""Station tools shared by live observation and private replay."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
RETAIL = HERE.parent
ROOT = RETAIL.parents[1]
SSH = ["ssh", "-T", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "tidybot_openarm"]
IMAGE = "openarm-single-temporal:local"
sys.path.insert(0, str(RETAIL))


def acquire(folder, encoders, seconds, *, baseline=False, chest_only=False, supported_start=False, mount_rgb=False, shelf_depth=False):
    if shelf_depth and not supported_start:
        raise ValueError("Shelf depth requires a supported start")
    if mount_rgb and (not encoders or baseline or chest_only or supported_start):
        raise ValueError("RGB mount survey needs both cameras and stationary encoders")
    if supported_start and not chest_only:
        raise ValueError("supported start requires the attended chest scan")
    if chest_only and (not encoders or baseline):
        raise ValueError("lift preview requires encoders and a chest observation")
    if baseline and not encoders:
        raise ValueError("baseline requires --encoders")
    files = [
        HERE / "rgb_check.py",
        HERE / "capture.py",
        HERE / "nuc.py",
        ROOT / ".agents/skills/openarm-can-diagnostics/scripts/can_preflight.py",
    ]
    files += [
        RETAIL / name
        for name in (
            "host.py",
            "ros-domain-id",
            "wire.py",
            "route.py",
            "shelf-route.json",
            "startup_feedback.py",
            "running_driver.py",
            "ros_domains.py",
            "supported_stop.py",
        )
    ]
    files += [
        ROOT / "hardware/hand_guided" / name
        for name in ("chest_depth.py", "camera_domains.py", "temporal_input.py")
    ]
    remote = subprocess.check_output(
        [*SSH, "umask 077; mktemp -d /tmp/pouch-scan-XXXXXXXX"], text=True
    ).strip()
    if not re.fullmatch(r"/tmp/pouch-scan-[a-zA-Z0-9]{8}", remote):
        raise RuntimeError("bad NUC staging path")
    (folder / "remote.txt").write_text(remote + "\n")
    print(f"NUC {remote}", flush=True)
    with tempfile.TemporaryFile() as buf:
        with tarfile.open(fileobj=buf, mode="w") as archive:
            for f in files:
                item = archive.gettarinfo(str(f), arcname=f.name)
                item.mtime = 0
                with f.open("rb") as source:
                    archive.addfile(item, source)
        buf.seek(0)
        command = shlex.join(
            [
                "env",
                "OPENARM_DIRECT_START=" + str(int(os.getenv("OPENARM_DIRECT_START") == "1")),
                "python3",
                "nuc.py",
                "mount-rgb"
                if mount_rgb
                else "shelf-depth"
                if shelf_depth
                else "active"
                if supported_start
                else "baseline"
                if baseline
                else "lift"
                if chest_only
                else "encoders"
                if encoders
                else "images",
                str(seconds),
            ]
        )
        result = subprocess.run(
            [*SSH, f"set -e; cd {remote}; tar xf -; {command}"], stdin=buf, timeout=65,
            stderr=subprocess.PIPE if supported_start else None,
        )
    if supported_start:
        (folder / "capture.log").write_bytes(result.stderr)
    for name in ("before.json", "after.json", "native.urdf", "data.npz"):
        if result.returncode and name == "data.npz":
            continue
        with (folder / name).open("xb") as stream:
            copy = subprocess.run([*SSH, f"cat {remote}/{name}"], stdout=stream, timeout=25)
        if not result.returncode:
            copy.check_returncode()
    if result.returncode and supported_start:
        lines = result.stderr.decode(errors="replace").splitlines()
        reason = next((line.removeprefix("STARTUP_HOLD ") for line in lines
                       if line.startswith("STARTUP_HOLD ")), None)
        if reason is None:
            reason = next((line for line in lines if line.startswith(
                ("RuntimeError:", "ValueError:", "TimeoutError:", "ssh:"))), "NUC 取像失敗")
        raise ValueError(f"{reason} 本次紀錄見 active-data/capture.log。")
    result.check_returncode()
    # Remove only our successful temporary transfer. Errors keep a private diagnostic copy.
    subprocess.run([*SSH, f"rm -rf -- {remote}"], check=True)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def temporal_sources():
    cache = Path(os.environ.get("OPENARM_STUDY_CACHE", Path.home() / ".cache/openarm-multimodal"))
    manifest = json.loads((HERE / "runtime.json").read_text())
    vendor = Path(os.environ.get("MAST3R_ROOT", cache / "mast3r-python"))
    runtime = cache / manifest["runtime_sha256"]
    tree = hashlib.sha256()
    for f in sorted(vendor.rglob("*.py")):
        tree.update(f.relative_to(vendor).as_posix().encode() + b"\0")
        tree.update(bytes.fromhex(digest(f)))
    if tree.hexdigest() != manifest["python_tree_sha256"]:
        raise ValueError("unexpected MASt3R Python tree")
    for name, expected in manifest["temporal_files"].items():
        if digest(runtime / name) != expected:
            raise ValueError(f"unexpected temporal runtime file {name}")
    return vendor, runtime, manifest["backbone_sha256"]


def assets():
    vendor, runtime, expected = temporal_sources()
    weight = Path(
        os.environ.get(
            "MAST3R_WEIGHTS",
            ROOT
            / "當前資料/active_risk_isaac/assets/local/weights/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth",
        )
    )
    if not weight.exists() and not os.environ.get('MAST3R_WEIGHTS'):
        weight = Path.home() / '.cache/openarm-multimodal/backbone' / (expected + '.pth')
    if digest(weight) != expected:
        raise ValueError("unexpected MASt3R checkpoint")
    return vendor, weight, runtime


def survey_file(folder):
    reference = ROOT / 'hardware/hand_guided/chest-survey.json'
    request = folder / 'request.json'
    if not request.exists():
        return reference
    from geometry import rigid
    req = json.loads(request.read_text())
    if req['capture_sha256'] != digest(folder / 'data.npz'):
        raise ValueError('Temporal survey belongs to a different capture')
    pose = rigid(req['chest']['base_from_chest'])
    output = folder / 'temporal-survey.json'
    output.write_text(json.dumps(dict(base_from_camera=pose.tolist()), allow_nan=False))
    return output


def gpu_command(folder):
    vendor, weight, runtime = assets()
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--gpus",
        "all",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "-e",
        "HOME=/tmp",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
    ]
    for src, target in (
        (vendor, "/vendor"),
        (weight, "/model.pth"),
        (runtime, "/runtime"),
        (HERE, "/task"),
    ):
        cmd += ["-v", f"{src.resolve()}:{target}:ro"]
    if folder is not None:
        cmd += [
            "-v", f"{(folder / 'data.npz').resolve()}:/scan.npz:ro",
            "-v", f"{survey_file(folder).resolve()}:/survey.json:ro",
        ]
    return cmd


def gpu(folder):
    cmd = gpu_command(folder)
    with (folder / "gpu.log").open("w") as stream:
        subprocess.run([*cmd, IMAGE], stdout=stream, stderr=subprocess.STDOUT, timeout=120, check=True)
    line = (folder / "gpu.log").read_text().split("TEMPORAL_RESULT ")[-1].splitlines()[0]
    return json.loads(line)


def plan(folder, request):
    (folder / "request.json").write_text(json.dumps(request, allow_nan=False))
    cmd = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-e",
        "HOME=/tmp",
        "-e",
        "ROS_DOMAIN_ID=189",
        "-e",
        "ROS_LOCALHOST_ONLY=1",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-v",
        f"{RETAIL}:/task:ro",
        "-v",
        f"{folder.resolve()}:/scan:ro",
        "--entrypoint",
        "bash",
        "laiting-isaac-verified-control:humble",
        "/opt/right-curl/app/env.sh",
        "bash",
        "-ec",
        """ros2 launch /task/single/planning.launch.py &
         trap 'kill -INT "$!" 2>/dev/null || true' EXIT
         python3 -u /task/single/planner.py""",
    ]
    with (folder / "moveit.log").open("w") as stream:
        subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=100)
    line = (folder / "moveit.log").read_text().split("PLAN_RESULT ")[-1].splitlines()[0]
    return json.loads(line)
