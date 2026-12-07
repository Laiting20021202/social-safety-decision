"""MoveIt adapter in an isolated Humble container. No actuator clients."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from active.client import Planner, stop


@contextmanager
def planning(folder):
    """Own a simulation-only worker on the private planning graph."""
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        ROS_LOCALHOST_ONLY="1",
        ROS_DOMAIN_ID="191",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENARM_MOVEIT_MODEL_DIR=str(folder),
    )
    for key in ("ROS_DISCOVERY_SERVER", "FASTRTPS_DEFAULT_PROFILES_FILE"):
        env.pop(key, None)
    with (folder / "planning.log").open("w") as log:
        server = subprocess.Popen(
            ["ros2", "launch", str(root / "single/planning.launch.py")],
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
        )
        try:
            worker = subprocess.Popen(
                [sys.executable, "-u", str(root / "sim3d/plan_worker.py")],
                env=env,
                start_new_session=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
            )
            try:
                client = Planner(server, worker)
                try:
                    if not client.request(None, lambda: None).get("ready"):
                        raise RuntimeError("Simulation planner not ready")
                except (RuntimeError, TimeoutError):
                    log.flush()
                    print(
                        (folder / "planning.log").read_text()[-8000:],
                        file=sys.stderr,
                        flush=True,
                    )
                    raise
                yield client
            finally:
                worker.stdin.close()
                stop(worker)
        finally:
            stop(server)


def main():
    folder = Path("/tmp/check")
    folder.mkdir()
    for name in ("request.json", "native.urdf", "robot.srdf"):
        (folder / name).write_bytes((Path("/model") / name).read_bytes())
    manifest = Path("/model/sim-fixture.json")
    if manifest.exists():
        (folder / manifest.name).write_bytes(manifest.read_bytes())
    with planning(folder) as client:
        print("PLANNER_READY", flush=True)
        for line in sys.stdin:
            command = json.loads(line)
            try:
                result = client.request(command, lambda: None)
            except ValueError as exc:
                result = {"error": str(exc)}
            print("CHECKED " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
