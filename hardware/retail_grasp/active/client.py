"""Keep planning on a separate loopback graph, with no execution capabilities."""

import json
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]


def stop(proc, *, graceful=False):
    if proc.poll() is None:
        if graceful:
            # The worker reads EOF. The launcher forwards one SIGINT to its
            # own child. Signaling the whole group here would interrupt both twice.
            if proc.stdin is None:
                proc.send_signal(signal.SIGINT)
        else:
            os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


class Planner:
    def __init__(self, server, worker):
        self.server = server
        self.worker = worker
        self.sequence = 0

    def request(self, cmd, poll, timeout=35):
        if cmd is not None:
            if cmd.get("rise_m") or cmd.get("shelf_first"):
                # A higher crossing can try several supported slots and complete exits.
                # Continue polling encoders and the hand guard throughout the solve.
                timeout = max(timeout, 120)
            self.sequence += 1
            cmd = {**cmd, "request_id": self.sequence}
            self.worker.stdin.write(json.dumps(cmd, allow_nan=False) + "\n")
            self.worker.stdin.flush()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            before = time.monotonic()
            if poll() is True:
                # The operator may have spent longer than the RPC budget in
                # a confirmed hold. Drain this one reply before any new write.
                deadline += time.monotonic() - before
            if self.worker.poll() is not None or self.server.poll() is not None:
                raise RuntimeError("local planning process exited")
            if not select.select([self.worker.stdout], [], [], 0.012)[0]:
                continue
            line = self.worker.stdout.readline()
            if not line.startswith("ANSWER "):
                continue
            answer = json.loads(line[7:])
            if cmd is not None and answer.pop("request_id", None) != self.sequence:
                raise RuntimeError("planning response does not match request")
            if "error" in answer or "hold" in answer:
                raise ValueError(str(answer.get("error", answer.get("hold"))))
            return answer
        raise TimeoutError("local MoveIt timed out")


@contextmanager
def planning(folder, poll, *, container=False, flow=False):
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
        if container:
            command = [
                "docker", "run", "--rm", "--init", "--network", "none",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--user", f"{os.getuid()}:{os.getgid()}", "-i",
                "-e", "HOME=/tmp", "-e", "ROS_LOCALHOST_ONLY=1", "-e", "ROS_DOMAIN_ID=191",
                "-e", "OPENARM_MOVEIT_MODEL_DIR=/scan", "-e", "OPENBLAS_NUM_THREADS=1",
                "-v", f"{HERE}:/task:ro", "-v", f"{folder}:/scan:ro", "--entrypoint", "bash",
                "laiting-isaac-verified-control:humble", "/opt/right-curl/app/env.sh", "bash", "-ec",
                """ros2 launch /task/single/planning.launch.py >&2 &
                trap 'kill -INT "$!" 2>/dev/null || true' EXIT
                python3 -u /task/active/worker.py""",
            ]
            worker = subprocess.Popen(command, start_new_session=True, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=log, text=True)
            try:
                client = Planner(worker, worker)
                if not client.request(None, poll).get("ready"):
                    raise RuntimeError("planner not ready")
                yield client
            finally:
                worker.stdin.close()
                stop(worker)
            return
        launch_env = env
        if flow:
            from fixed_moveit import planner_environment
            launch_env = {**env, **planner_environment()}
        server = subprocess.Popen(
            ["ros2", "launch", str(HERE / "single/planning.launch.py")],
            env=launch_env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
        )
        try:
            worker = subprocess.Popen(
                [sys.executable, "-u", str(HERE / "active/worker.py")],
                env=env,
                start_new_session=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
            )
            try:
                client = Planner(server, worker)
                if not client.request(None, poll).get("ready"):
                    raise RuntimeError("planner not ready")
                yield client
            finally:
                worker.stdin.close()
                stop(worker, graceful=flow)
        finally:
            stop(server, graceful=flow)


def curve_samples(path, *, times=None, interpolation_margins=None):
    # Bound the total angular excursion by the Bernstein velocity hull. Use
    # a separate limit for the two fingers driven by the one width command.
    samples = []
    intervals = []
    for i, (a, b) in enumerate(zip(path.curve.x, path.curve.x[1:])):
        bounds = np.max(abs(path.velocity.c[:, i]), axis=0) * (b - a)
        n = max(1, int(np.ceil(max(sum(bounds[:-1]) / 0.012, bounds[-1] / 0.001))))
        if n + len(samples) > 14999:
            raise ValueError("excessive spline length")
        grid = np.linspace(a, b, n, endpoint=False)
        samples.extend(path.curve(grid).tolist())
        if times is not None:
            times.extend(grid)
        if interpolation_margins is not None:
            # With a 2 m reach bound, the nearest of two adjacent samples
            # covers at most half this interval's bounded excursion.
            intervals.extend([(2 * sum(bounds[:-1]) + bounds[-1]) / (2 * n)] * n)
    if times is not None:
        times.append(path.duration)
    if interpolation_margins is not None:
        interpolation_margins.extend(np.maximum([0., *intervals], [*intervals, 0.]))
    return [*samples, path.curve(path.duration).tolist()]
