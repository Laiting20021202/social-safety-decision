"""Rehearse a measured left-arm lift with the installed JTC in a networkless mock container."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from xml.etree import ElementTree as ET

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from route import ARM, LEFT_FINGER
from trajectory_profile import Profile

JTC = "left_joint_trajectory_controller"
LEFT = (*ARM["left"], LEFT_FINGER)
CONFIG_HASH = "be72b4744050693d8a2750a2a34c1495f6974cab44b358f53f54470baae9b230"


def mock_description(xml, initial):
    root = ET.fromstring(xml)
    blocks = root.findall("ros2_control")
    if len(blocks) != 2 or sorted(x.get("name") for x in blocks) != [
        "openarm_left_hardware_interface",
        "openarm_right_hardware_interface",
    ]:
        raise ValueError("unexpected control layout")
    for block in blocks:
        if block.get("name") == "openarm_right_hardware_interface":
            root.remove(block)
            continue
        if [j.get("name") for j in block.findall("joint")] != list(LEFT):
            raise ValueError("unexpected joint order")
        hw = block.find("hardware")
        if (
            hw.findtext("param[@name='can_interface']") != "can1"
            or hw.findtext("param[@name='arm_prefix']") != "left_"
        ):
            raise ValueError("unexpected left assignment")
        hw.clear()
        ET.SubElement(hw, "plugin").text = "mock_components/GenericSystem"
        for j in block.findall("joint"):
            q = float(initial[j.get("name")])
            if not np.isfinite(q):
                raise ValueError("non-finite initial angle")
            j.find("state_interface[@name='position']/param[@name='initial_value']").text = str(q)
    if len(root.findall(".//ros2_control")) != 1 or [e.text for e in root.findall(".//plugin")] != [
        "mock_components/GenericSystem"
    ]:
        raise ValueError("expected one mock component")
    return ET.tostring(root, encoding="unicode")


def test_path(node, path, initial, *, challenge_request=None):
    import rclpy
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from builtin_interfaces.msg import Duration

    latest = {}

    def read(msg):
        if set(msg.name) != set(LEFT) or len(msg.position) != 8:
            raise ValueError("joint broadcast was not exclusively left")
        latest.update(zip(msg.name, msg.position))
        if challenge_request is not None:
            latest["stamp_ns"] = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec

    node.create_subscription(JointState, "/joint_states", read, 5)
    pub = node.create_publisher(JointTrajectory, "/" + JTC + "/joint_trajectory", 1)
    end = time.monotonic() + 5
    while not latest or pub.get_subscription_count() != 1:
        if time.monotonic() > end:
            raise RuntimeError("mock joint state or JTC missing")
        rclpy.spin_once(node, timeout_sec=0.05)

    def error(q):
        return max(abs(latest[n] - v) for n, v in zip(LEFT, q))

    start = [initial[k] for k in LEFT]
    if error(start) > 1e-6 or not np.allclose(start[:7], path[0], atol=1e-7):
        raise ValueError("mock does not hold measured start")
    print("MOCK measured start held", list(LEFT), flush=True)
    residuals = []
    for target in path[1:]:
        goal = [*target, start[-1]]
        # Stop at every knot so JTC interpolation stays on the checked spans.
        profile = Profile(start, [goal], rate=4.0)
        msg = JointTrajectory(joint_names=list(ARM["left"]))
        for t in profile.curve.x:
            q, v, a = profile.sample(t)
            s, ns = divmod(round(t * 1e9), 10**9)
            msg.points.append(
                JointTrajectoryPoint(
                    positions=q[:7].tolist(),
                    velocities=v[:7].tolist(),
                    accelerations=a[:7].tolist(),
                    time_from_start=Duration(sec=s, nanosec=ns),
                )
            )
        if challenge_request is not None:
            from mock_lift_stop import challenge

            return challenge(node, JTC, msg, initial, Path("/scan/native.urdf").read_text(),
                             challenge_request, latest, profile.duration)
        pub.publish(msg)
        begin = time.monotonic()
        while time.monotonic() - begin < profile.duration + 0.25:
            rclpy.spin_once(node, timeout_sec=0.04)
            if abs(latest[LEFT_FINGER] - start[-1]) > 1e-7:
                raise ValueError("mock gripper changed")
        residuals.append(error(goal))
        if not np.isfinite(residuals).all() or max(residuals) > 1e-4:
            raise ValueError(f"mock endpoint mismatch {residuals}")
        print("MOCK reached", len(residuals), profile.duration, residuals[-1], flush=True)
        start = goal
    print(
        "LEFT_MOCK_RESULT",
        json.dumps(dict(residuals=residuals, joints=sorted(latest), motion_authority=False)),
        flush=True,
    )


def main():
    import rclpy
    from ament_index_python.packages import get_package_share_directory

    if (
        not Path("/.dockerenv").exists()
        or os.getenv("ROS_DOMAIN_ID") != "189"
        or os.getenv("ROS_LOCALHOST_ONLY") != "1"
        or {f.name for f in Path("/sys/class/net").iterdir()} != {"lo"}
    ):
        raise ValueError("requires isolated container on localhost domain 189")
    folder = Path("/scan")
    initial = json.loads((folder / "request.json").read_text())["joints"]
    record = json.loads((folder / "plan.json").read_text())
    view = record["left_view"]
    if (
        record["motion_authority"] is not False
        or "hold" in view
        or view.get("strategy") not in {"DIRECT", "REPLAN"}
        or record["capture_sha256"] != hashlib.sha256((folder / "data.npz").read_bytes()).hexdigest()
    ):
        raise ValueError("no matching lift forecast")
    xml = mock_description((folder / "native.urdf").read_text(), initial)
    src = (
        Path(get_package_share_directory("openarm_bringup"))
        / "config/v10_controllers/openarm_v10_bimanual_controllers.yaml"
    )
    if hashlib.sha256(src.read_bytes()).hexdigest() != CONFIG_HASH:
        raise ValueError("controller configuration changed")
    params = yaml.safe_load(src.read_text())
    options = params["controller_manager"]["ros__parameters"]
    names = ["joint_state_broadcaster", JTC]
    selected = {
        "controller_manager": {"ros__parameters": {k: options[k] for k in ("update_rate", *names)}}
    }
    selected["controller_manager"]["ros__parameters"]["robot_description"] = xml
    selected[JTC] = params[JTC]
    config = Path("/tmp/left-mock.yaml")
    config.write_text(yaml.safe_dump(selected))
    manager = subprocess.Popen(
        [
            "ros2",
            "run",
            "controller_manager",
            "ros2_control_node",
            "--ros-args",
            "--params-file",
            str(config),
        ]
    )
    try:
        for name in names:
            subprocess.run(
                [
                    "ros2",
                    "run",
                    "controller_manager",
                    "spawner",
                    name,
                    "--controller-manager-timeout",
                    "8",
                ],
                check=True,
                timeout=15,
            )
        rclpy.init()
        node = rclpy.create_node("left_lift_mock")
        try:
            req = None
            if sys.argv[1:] == ["--obstacle"]:
                req = json.loads((folder / "request.json").read_text())
                if not req.get("lift_only") or req.get("synthetic_fixture") is not True:
                    raise ValueError("Obstacle rehearsal requires the isolated RGB forecast")
            test_path(node, view["path"], initial, challenge_request=req)
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
    finally:
        manager.terminate()
        manager.wait(timeout=4)


if __name__ == "__main__":
    main()
