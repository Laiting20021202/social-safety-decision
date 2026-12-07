"""Run the existing Temporal stream on the lab's ARM64 Thor GPU over SSH."""

import re
import shlex
import subprocess
import tarfile
from contextlib import contextmanager
from io import BytesIO

import station

SSH = [
    "ssh",
    "-T",
    "-x",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=5",
    "-o",
    "ServerAliveInterval=5",
    "-o",
    "ServerAliveCountMax=2",
    "thor",
]
IMAGE = "openarm-temporal-mast3r:thin-chest"
START = """set -eu
printf '%s  %s\n' "$1" "$MAST3R_WEIGHTS" | sha256sum --check --status
export OPENARM_TEMPORAL_BACKBONE="$MAST3R_WEIGHTS"
exec python3 -u /task/temporal.py --stream
"""


@contextmanager
def command(folder):
    vendor, runtime, backbone = station.temporal_sources()
    archive = BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for source, name in [
            (vendor, "vendor"),
            (runtime, "runtime"),
            (station.HERE / "temporal.py", "task/temporal.py"),
            (station.HERE / "temporal_stream.py", "task/temporal_stream.py"),
            (station.ROOT / "hardware/hand_guided/chest-survey.json", "survey.json"),
            (folder / "data.npz", "scan.npz"),
        ]:
            tar.add(source, name)
    stage = subprocess.check_output(
        [*SSH, "umask 077; mktemp -d /tmp/openarm-temporal-XXXXXXXX"],
        text=True,
        timeout=12,
    ).strip()
    if not re.fullmatch(r"/tmp/openarm-temporal-[A-Za-z0-9]{8}", stage):
        raise ValueError("Unexpected Thor scratch directory")
    clean = shlex.join(["rm", "-rf", "--", stage])
    try:
        subprocess.run(
            [*SSH, shlex.join(["tar", "-xmzf", "-", "-C", stage])],
            input=archive.getvalue(),
            check=True,
            timeout=45,
        )
        docker = [
            "docker",
            "run",
            "--rm",
            "--init",
            "-i",
            "--network",
            "none",
            "--pull",
            "never",
            "--runtime",
            "nvidia",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-e",
            "HOME=/tmp",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            "OMP_NUM_THREADS=1",
            "-e",
            "HF_HUB_OFFLINE=1",
        ]
        for name, target in [
            ("vendor", "/vendor"),
            ("runtime", "/runtime"),
            ("task", "/task"),
            ("scan.npz", "/scan.npz"),
            ("survey.json", "/survey.json"),
        ]:
            docker += ["-v", f"{stage}/{name}:{target}:ro"]
        docker += ["--entrypoint", "bash", IMAGE, "-ec", START, "stream", backbone]
        yield [*SSH, f"trap {shlex.quote(clean)} EXIT; {shlex.join(docker)}"]
    finally:
        subprocess.run([*SSH, clean], timeout=12, check=True)
