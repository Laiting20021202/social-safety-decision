"""Select the production entry point without ever connecting to a device."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess

import pytest


@pytest.fixture
def launch(tmp_path):
    entry = tmp_path / "voxel-grasp-test"
    shutil.copy2(Path(__file__).with_name(entry.name), entry)
    fake = tmp_path / "openarm-cod-test"
    fake.write_text("""#!/bin/bash
if [[ "$2" == --isaac ]]; then
    [[ "$OPENARM_SHOULDER_VIEW" == /test/shoulder ]] || exit 3
else
    [[ -z "$OPENARM_SHOULDER_VIEW" ]] || exit 4
fi
echo "$@"
echo "scope=${OPENARM_X9_ASSETS:-} fixture=${OPENARM_X9_REFERENCE:-} display=${OPENARM_HAND_VOXEL_DISPLAY_ONLY:-}"
""")
    fake.chmod(0o700)
    build = tmp_path / "shoulder_view" / "build.sh"
    build.parent.mkdir()
    build.write_text("#!/bin/bash\necho /test/shoulder\n")
    build.chmod(0o700)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"test-only")
    # Keep the production digest pinned. Exercise the wrapper in isolation.
    entry.write_text(entry.read_text().replace(
        "d90a218cabf525dab8f2e1efc09fed42b06d79af3a4a74e2887d866e42076ff9",
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
    for name in ("AAA_stride.npz", "Kun_stride.npz", "Sheila_anim.usd", "aisle_shoppers.usdc"):
        (tmp_path/name).write_bytes(b"asset")
    def call(*args):
        env = dict(os.environ, OPENARM_HAND_VOXEL_CHECKPOINT=str(checkpoint),
                   OPENARM_X9_REFERENCE="old", OPENARM_SHOULDER_VIEW="/old",
                   OPENARM_X9_ASSETS=str(tmp_path),
                   OPENARM_GRASP_RUN_DIR=str(tmp_path), OPENARM_HAND_VOXEL_DISPLAY_ONLY="1")
        return subprocess.run([entry, *args], env=env, capture_output=True, text=True)
    return call


def test_sim_and_hardware_use_one_controller(launch):
    sim = launch("--isaac", "--start", "--hand", "inside")
    assert sim.returncode == 0 and sim.stdout.startswith("grasp-test --isaac --start --hand inside\n")
    assert "fixture= display=\n" in sim.stdout
    hardware = launch("--hardware", "--preview")
    assert hardware.returncode == 0
    assert hardware.stdout == "grasp-test --preview\nscope= fixture= display=\n"


def test_no_implicit_device_or_bad_checkpoint(launch, tmp_path):
    for args in ((), ("--start",), ("--hardware", "--start", "--hand", "inside"),
                 ("--isaac", "--device"), ("--isaac", "--preview", "--start")):
        result = launch(*args)
        assert result.returncode == 2 and not result.stdout
    (tmp_path/"model.pt").write_bytes(b"other")
    for backend in ("--hardware", "--isaac"):
        result = launch(backend, "--start")
        assert result.returncode == 1 and not result.stdout
