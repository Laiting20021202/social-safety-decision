"""Attended empty take13 replay with the feedback, planner and JTC loop on the New NUC."""
from contextlib import closing
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time

from fixed_motion import HERE, controller_session, motor_names, preflight
from fixed_profile import HOSTNAME, NUC, OBSTACLE_TOPIC
from motion import Heartbeat
from native import report
from route import JOINTS, LEFT_FINGER, REST_ENCODER_BAND
from wire import Wire


def verify_hold(ros, raw):
    """Cross-check the stationary start against the independent CAN stream."""
    for joint in (*JOINTS, LEFT_FINGER):
        limit = .002 if "finger" in joint else REST_ENCODER_BAND
        if not abs(ros[joint] - raw[joint][1]) <= limit:
            raise RuntimeError(f"{joint} start disagrees with CAN, ROS {ros[joint]:.6f}, CAN {raw[joint][1]:.6f}")


def bundle(output, archive):
    root = HERE.parents[1]
    with tarfile.open(fileobj=output, mode="w") as tar:
        for folder in (HERE, HERE/"active", HERE/"single", root/"hardware/hand_guided"):
            for path in folder.glob("*.py"):
                if not path.name.startswith("test_"):
                    tar.add(path, arcname=path.relative_to(root))
        for name in ("shelf-route.json", "taught-route.json", "grip-response.json", "single/runtime.json", "ros-domain-id"):
            tar.add(HERE/name, arcname=(HERE/name).relative_to(root))
        tar.add(root/".agents/skills/openarm-can-diagnostics/scripts/can_preflight.py",
                arcname="hardware/retail_grasp/can_preflight.py")
        if reader := os.getenv("OPENARM_CANDUMP"):
            tar.add(Path(reader).resolve(strict=True), arcname="hardware/retail_grasp/candump")
        tar.add(archive.resolve(), arcname="validation.zip")


def launch(config, archive):
    if not sys.stdin.isatty() or os.getenv("OPENARM_GRASP_IO") == "isaac":
        raise RuntimeError("NUC replay requires an attended physical terminal")
    folder = Path(tempfile.mkdtemp(prefix="openarm-fixed-", dir=Path.home()/".local/state"))
    dest = "/tmp/" + folder.name
    ssh = ["ssh", "-T", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", NUC]
    docker = ["docker", "exec", "-i", "-w", dest]
    target = shlex.quote(config.container)
    print(f"Workstation preflight at {folder}, NUC {config.container}:{dest}", flush=True)
    with tempfile.TemporaryFile() as stream:
        bundle(stream, archive)
        stream.seek(0)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        stage = (f'test "$(hostname)" = {HOSTNAME} && docker exec {target} mkdir -m 700 {dest} && '
                 + shlex.join([*docker, config.container, "bash", "-ec",
                               f'tar -xf - && echo "{digest}  validation.zip" | sha256sum -c -']))
        subprocess.run([*ssh, stage], stdin=stream, check=True, timeout=120)
    preflight(config, folder)
    if profile := os.getenv("OPENARM_NUC_DDS_PROFILE"):
        if not Path(profile).is_absolute():
            raise ValueError("OPENARM_NUC_DDS_PROFILE must be absolute inside openarm-dev-lab")
        docker.extend(["-e", f"FASTRTPS_DEFAULT_PROFILES_FILE={profile}"])
    command = """set -e
source /opt/ros/humble/setup.bash
source /root/openarm/ros2_ws/install/local_setup.bash
export ROS_DOMAIN_ID=4 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/hardware/retail_grasp:$PWD/hardware/retail_grasp/single:$PWD/hardware/hand_guided:${PYTHONPATH:-}"
if [[ -n "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" ]]; then test -s "$FASTRTPS_DEFAULT_PROFILES_FILE"; fi
exec flock --nonblock --no-fork /tmp/openarm-dev-lab-fixed-motion.lock python3 -u hardware/retail_grasp/fixed_nuc.py"""
    if mode := getattr(config, "empty_stream", None):
        from fixed_empty import verify_route
        verify_route(config, archive, mode)
        command += " " + shlex.quote(mode)
    remote = shlex.join([*docker, config.container, "bash", "-c", command])
    with subprocess.Popen([*ssh, remote], stdin=subprocess.PIPE, bufsize=0) as proc:
        try:
            while proc.poll() is None:
                proc.stdin.write(b".\n")
                time.sleep(.15)
        except BrokenPipeError:
            pass
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                raise
        if proc.returncode:
            raise RuntimeError(f"NUC replay stopped. Evidence in {dest}")


def run(mode=None):
    from fixed_isaac_motion import ObstacleTopic, RecordedDrive, Recording
    from host import require_heartbeat

    folder = Path.cwd()
    (folder/"run-started").touch(exist_ok=False)
    config = Recording(folder/"validation.zip")
    config.verify_robot(config.recorded_urdf, physical=False)
    if mode is not None:
        from fixed_empty import EmptyTransfer, verify_route
        verify_route(config, folder/"validation.zip", mode)
        config.empty_stream = mode
    if os.getenv("ROS_DOMAIN_ID") != str(config.control_domain) or os.getenv("ROS_LOCALHOST_ONLY") != "0":
        raise RuntimeError("Wrong New NUC ROS graph")
    with closing(Wire(buses=motor_names(config.buses))) as wire:
        wire.wait_initial(enabled=True)
        require_heartbeat()
        heartbeat = Heartbeat(False)
        heartbeat.in_motion = True

        def check():
            heartbeat.check()
            wire.current(enabled=True)

        with controller_session(config, ObstacleTopic, folder, operator=check) as (node, planner, stop, initial):
            _, actual, _ = node.state(require_pair=True)
            if max(abs(a - b) for a, b in zip(actual, initial)) > REST_ENCODER_BAND:
                raise RuntimeError("Supported pose changed while starting the NUC planner")
            msg = node.last[1]
            left = dict(zip(msg.name, msg.position))[LEFT_FINGER]
            verify_hold(dict(zip(JOINTS, actual)) | {LEFT_FINGER: left}, wire.current(enabled=True))
            if mode is not None:
                verify_route(config, folder/"validation.zip", mode, live_xml=node.xml)
                drive = EmptyTransfer(node, config, planner, stop, actual, wire=wire, mode=mode)
                stop.player = drive.player
                if mode == "flow":
                    from fixed_moveit import MoveItExecution
                    with closing(MoveItExecution(node, folder)) as drive.execution:
                        drive.execution.start(drive.poll)
                        drive.execute_empty()
                else:
                    drive.execute_empty()
                return
            drive = RecordedDrive(node, config, planner, stop, actual)
            stop.player = drive.player
            report("recorded_motion_enabled", topic=OBSTACLE_TOPIC, executor="openarm-dev-lab")
            drive.execute("empty")


if __name__ == "__main__":
    try:
        if len(sys.argv) > 2:
            raise ValueError("Expected at most one transfer mode")
        run(sys.argv[1] if len(sys.argv) == 2 else None)
    except (KeyboardInterrupt, RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        report("fixed_motion_stopped", reason=str(exc) or "operator interrupted")
        raise SystemExit(1) from None
