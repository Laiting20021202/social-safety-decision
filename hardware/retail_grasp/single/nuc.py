"""One bounded NUC measurement, with the same exclusivity gate as the retail launcher."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from host import CONTAINER, ENV, LOCK, check_snapshot, info, owners, stage_candump
from can_preflight import collect, run


def snapshot(label, idle):
    report = collect(["can0", "can1"], 0.6, expect_idle=idle)
    report["ros"] = run(
        [
            "docker",
            "exec",
            CONTAINER,
            "bash",
            "-ec",
            ENV + "ros2 node list --no-daemon --spin-time 1; ros2 topic list --no-daemon --spin-time 1",
        ],
        10,
    )
    Path(label + ".json").write_text(json.dumps(report))
    if idle:
        check_snapshot(report, label, idle=True)
        if report["ros"]["returncode"] or owners():
            raise RuntimeError("could not establish exclusive encoder access")
    return report


def capture(encoders, duration, baseline=False, chest_only=False, supported_start=False, rgb_only=False, shelf_depth=False):
    record = info(CONTAINER)
    if not record["State"]["Running"] or record["HostConfig"]["NetworkMode"] != "host":
        raise RuntimeError("openarm-dev must be running in the host network")
    cid = record["Id"]
    current = owners()
    existing = encoders and supported_start and current == [CONTAINER]
    if os.getenv('OPENARM_DIRECT_START') == '1' and not existing:
        raise RuntimeError('直接啟動需要已運行的 openarm-dev 原生控制器。')
    if encoders and current and not existing:
        raise RuntimeError("取像需要唯一的 openarm-dev 原生控制器，或閒置 CAN。")
    remote = subprocess.check_output(
        ["docker", "exec", cid, "mktemp", "-d", "/tmp/one-bag-XXXXXXXX"], text=True
    ).strip()
    try:
        for name in (
            "capture.py",
            "rgb_check.py",
            "chest_depth.py",
            "camera_domains.py",
            "temporal_input.py",
            "startup_feedback.py",
            "running_driver.py",
            "ros_domains.py",
            "supported_stop.py",
            "wire.py",
            "route.py",
            "shelf-route.json",
        ):
            subprocess.run(["docker", "cp", name, cid + ":" + remote + "/"], check=True)
        if existing:
            stage_candump(cid, remote)
        exec_here = ["docker", "exec", "-w", remote, cid, "bash", "-ec"]
        subprocess.run(
            [
                *exec_here,
                ENV
                + """
file=$(ros2 pkg prefix --share openarm_description)/urdf/robot/v10.urdf.xacro
xacro "$file" arm_type:=v10 bimanual:=true ros2_control:=true use_fake_hardware:=false \
 right_can_interface:=can0 left_can_interface:=can1 gravity_compensation_scale:=0.6 > native.urdf
""",
            ],
            check=True,
        )
        subprocess.run(["docker", "cp", cid + ":" + remote + "/native.urdf", "native.urdf"], check=True)
        before = snapshot("before", encoders and not existing)
        if existing:
            check_snapshot(before, 'before_existing_capture')
        try:
            with open("data.npz", "xb") as data:
                command = ENV + 'exec timeout 28 python3 capture.py --seconds "$1"'
                if encoders:
                    command += " --encoders"
                if existing:
                    command += " --existing-driver"
                if chest_only:
                    command += " --chest-only"
                if supported_start:
                    command += " --supported-start"
                if shelf_depth:
                    command += " --shelf-depth"
                if rgb_only:
                    command += " --rgb-only"
                if baseline:
                    command += " --baseline"
                subprocess.run(
                    [*exec_here, command, "scan", str(duration)], stdout=data, check=True, timeout=32
                )
        finally:
            after = snapshot("after", encoders and not existing)
            if existing:
                check_snapshot(after, 'after_existing_capture')
        if existing and owners() != [CONTAINER]:
            raise RuntimeError("取像期間原生控制器的控制權已變更。")
        if encoders and not existing:
            for bus in ("can0", "can1"):
                a = before["after"][bus]["link"]["stats64"]
                b = after["before"][bus]["link"]["stats64"]
                for side in ("rx", "tx"):
                    delta = {k: b[side][k] - a[side][k] for k in ("packets", "errors", "dropped")}
                    if delta != {"packets": 16, "errors": 0, "dropped": 0}:
                        raise ValueError(f"unexpected traffic {bus} {side} {delta}")
    finally:
        if remote.startswith("/tmp/one-bag-") and Path(remote).parent == Path("/tmp"):
            subprocess.run(["docker", "exec", cid, "rm", "-rf", "--", remote], check=True)


if __name__ == "__main__":
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        capture(
            sys.argv[1] in ("encoders", "baseline", "lift", "active", "mount-rgb", "shelf-depth"),
            float(sys.argv[2]),
            sys.argv[1] == "baseline",
            sys.argv[1] in ("lift", "active", "shelf-depth"),
            sys.argv[1] in ("active", "shelf-depth"),
            sys.argv[1] == "mount-rgb",
            sys.argv[1] == "shelf-depth",
        )
