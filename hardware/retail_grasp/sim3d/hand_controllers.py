"""Run Humble joint trajectory and forward controllers against Isaac feedback."""

import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import yaml

from route import ARM, CONTROLLER, FINGER, GRIPPER, JOINTS, LEFT_FINGER


FILE = "ros2_ws/src/openarm_ros2/openarm_bringup/config/v10_controllers/openarm_v10_bimanual_controllers.yaml"


def native_config():
    lock = Path(__file__).resolve().parents[1] / "image/native-lock.json"
    expected = json.loads(lock.read_text())["files"][FILE]
    data = subprocess.check_output(
        [
            "docker",
            "run",
            "--pull=never",
            "--rm",
            "--network",
            "none",
            "--cap-drop",
            "ALL",
            "--entrypoint",
            "cat",
            os.environ.get("OPENARM_TEST_IMAGE", "laiting-openarm-test:humble"),
            "/root/openarm/" + FILE,
        ],
        timeout=20,
    )
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(
            "OpenArm V10 bimanual controller YAML differs from native-lock.json"
        )
    return data


@contextmanager
def controllers(out, *, workstation=False):
    if (
        os.environ.get("ROS_DOMAIN_ID") != ("198" if workstation else "197")
        or os.environ.get("ROS_LOCALHOST_ONLY") != "1"
    ):
        raise RuntimeError("Refusing a non-simulation controller domain")
    robot = ET.parse(out / "model/native.urdf").getroot()
    for node in robot.findall("ros2_control"):
        robot.remove(node)
    system = ET.SubElement(robot, "ros2_control", name="Isaac", type="system")
    hardware = ET.SubElement(system, "hardware")
    ET.SubElement(hardware, "plugin").text = "topic_based_ros2_control/TopicBasedSystem"
    ET.SubElement(hardware, "param", name="trigger_joint_command_threshold").text = "-1"
    with np.load(out / "anchor.npz") as anchor:
        for name, q in zip((*JOINTS, LEFT_FINGER), anchor["q"], strict=True):
            joint = ET.SubElement(system, "joint", name=name)
            ET.SubElement(joint, "command_interface", name="position")
            state = ET.SubElement(joint, "state_interface", name="position")
            ET.SubElement(state, "param", name="initial_value").text = str(float(q))
            ET.SubElement(joint, "state_interface", name="velocity")
            if workstation:
                ET.SubElement(joint, "state_interface", name="effort")
    native = out / "model/openarm_v10_bimanual_controllers.yaml"
    native.write_bytes(native_config())
    config = yaml.safe_load(native.read_bytes())
    joints = {name: list(ARM[side]) for side, name in CONTROLLER.items()}
    joints.update({GRIPPER: [FINGER], "left_gripper_controller": [LEFT_FINGER]})
    for name, expected in joints.items():
        if config[name]["ros__parameters"]["joints"] != expected:
            raise ValueError(f"Native controller joint order mismatch: {name}")
    cfg = out / "model/isaac-controllers.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "controller_manager": {
                    "ros__parameters": {
                        "use_sim_time": not workstation,
                        "robot_description": ET.tostring(robot, encoding="unicode")
                    }
                }
            }
        )
    )
    directory = Path("/opt/ros/humble/lib/controller_manager")
    with (out / "controllers.log").open("w") as log:
        process = subprocess.Popen(
            [
                directory / "ros2_control_node",
                "--ros-args",
                "--params-file",
                cfg,
                "--params-file",
                native,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            broadcasters = ["joint_state_broadcaster"] if workstation else []
            subprocess.run(
                [directory / "spawner", *broadcasters, *joints, "--activate-as-group"],
                timeout=35,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            (out / "controllers.ready").touch()
            yield
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
