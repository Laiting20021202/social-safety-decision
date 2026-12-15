"""Replay the saved right JTC reference on a networkless GenericSystem."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace as NS
from xml.etree import ElementTree as ET

import numpy as np
import rclpy
import yaml
from control_msgs.msg import JointTrajectoryControllerState
from fixed_empty import transit
from fixed_motion import CheckedPublisher, Drive, FixedSpanLag
from rclpy.qos import qos_profile_sensor_data
from route import ARM, CONTROLLER, FINGER, joint_limits
from trajectory_msgs.msg import JointTrajectory


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixed-horizon", action="store_true", help="Use the previous constant 51.7 ms window for this comparison"
    )
    parser.add_argument("--delay-ms", type=int, choices=(0, 20, 35, 55, 100), default=0)
    args = parser.parse_args()
    require(
        os.environ.get("ROS_DOMAIN_ID") == "189"
        and os.environ.get("ROS_LOCALHOST_ONLY") == "1"
        and {x.name for x in Path("/sys/class/net").iterdir()} == {"lo"},
        "networkless test only",
    )
    case = Path("/case")
    launch = json.loads((case / "actual-start.json").read_text())
    xml = (case / "native.urdf").read_text()
    require(
        hashlib.sha256(xml.encode()).hexdigest()
        == "0b520a6e3f58487b54811fb3f1b83c8fde9b5a3ad1151577c963152450fda5fb",
        "Expected the saved lab URDF",
    )
    # Recorded park from take13. The empty right finger was unloaded before the stream.
    park = (
        -7.322180383742881e-05,
        0.03746885133661243,
        -0.004465833610713156,
        0.012655215744766572,
        0.007847082591663963,
        -0.007374687818613379,
        -0.013848427221357209,
    )
    robot = ET.fromstring(xml)
    right = ARM["right"]
    side = CONTROLLER["right"]
    initial = (*launch["arm"][:7], *launch["right_ref"], 0.02558931560722258)
    cfg = NS(limits=joint_limits(xml), right_park=park)
    path = transit(cfg, initial, returning=True, mode="fast-return")
    require(abs(path.duration - 76.56514651271193) < 1e-6, "Wrong right-arm incident")
    if args.fixed_horizon:
        path.lookahead[:] = path.horizon
    # Check the same grid of braking tails used by the publisher.
    for _ in path.sample_batches():
        pass
    for h in robot.findall("ros2_control"):
        if h.attrib["name"] != "openarm_right_hardware_interface":
            robot.remove(h)
            continue
        plugin = h.find("hardware")
        plugin.clear()
        ET.SubElement(plugin, "plugin").text = "mock_components/GenericSystem"
        for j in h.findall("joint"):
            j.find("state_interface[@name='position']/param[@name='initial_value']").text = str(
                dict(zip((*right, FINGER), initial[7:]))[j.attrib["name"]]
            )
    require(
        [p.text for p in robot.findall(".//plugin")] == ["mock_components/GenericSystem"]
        and len(robot.findall("ros2_control")) == 1,
        "No physical plugins permitted",
    )
    config = {
        "controller_manager": {
            "ros__parameters": {
                "robot_description": ET.tostring(robot, encoding="unicode"),
                "update_rate": 100,
                side: {"type": "joint_trajectory_controller/JointTrajectoryController"},
            }
        },
        side: {
            "ros__parameters": {
                "joints": list(right),
                "command_interfaces": ["position"],
                "state_interfaces": ["position", "velocity"],
                "state_publish_rate": 100.0,
                "constraints": {
                    "goal_time": 15.0,
                    "stopped_velocity_tolerance": 0.03,
                    **{n: {"trajectory": 0.50, "goal": 0.05} for n in right},
                },
            }
        },
    }
    target = Path("/tmp/probe.yaml")
    target.write_text(yaml.safe_dump(config))
    ctrl = subprocess.Popen(
        ["/opt/ros/humble/lib/controller_manager/ros2_control_node", "--ros-args", "--params-file", str(target)]
    )
    try:
        subprocess.run(
            ["/opt/ros/humble/lib/controller_manager/spawner", side, "--controller-manager-timeout", "8"],
            check=True,
            timeout=20,
        )
        rclpy.init()
        node = rclpy.create_node("right_transfer_probe")
        states = []
        sent = []
        heard = []

        def record(m):
            require(tuple(m.joint_names) == right, "JTC axes changed")
            require(
                all(len(a) == 7 and np.isfinite(a).all()
                    for a in (m.reference.positions, m.feedback.positions, m.feedback.velocities)),
                "Missing or invalid mock JTC state",
            )
            states.append(
                (
                    m.header.stamp.sec * 10**9 + m.header.stamp.nanosec,
                    list(m.reference.positions),
                    list(m.feedback.positions),
                    list(m.feedback.velocities),
                )
            )

        node.create_subscription(
            JointTrajectoryControllerState, "/" + side + "/controller_state", record, qos_profile_sensor_data
        )
        topic = "/" + side + "/joint_trajectory"
        publisher = node.create_publisher(JointTrajectory, topic, 1)
        node.create_subscription(JointTrajectory, topic, lambda m: heard.append(time.monotonic_ns()), 10)

        def pump(dt):
            end = time.monotonic() + dt
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=max(0.0, end - time.monotonic()))

        pump(1.0)
        require(
            len(states) > 5
            and np.max(abs(np.asarray(states[-1][2]) - initial[7:14])) < 1e-6
            and publisher.get_subscription_count() == 2,
            "Mock start not ready",
        )
        drive = Drive.__new__(Drive)
        node.stage = "offline_fast_return"
        node.pump = pump
        node.empty_cycle = True
        drive.node = node

        def poll():
            pump(0.001)
            stamp, ref, actual, velocity = states[-1]
            drive.player.feedback_stamp = stamp
            require(
                0 <= node.get_clock().now().nanoseconds - stamp < 250000000,
                f"stale mock {(node.get_clock().now().nanoseconds - stamp) / 1e6}",
            )
            return (*initial[:7], *actual, initial[-1]), (0.0,) * 7 + (*velocity, 0.0)

        injected = []

        def publish(msg):
            origin = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            publisher.publish(msg)
            elapsed = (node.get_clock().now().nanoseconds - origin) / 1e9
            sent.append((origin, elapsed))
            if not injected and 33.5 <= elapsed < 33.52 and args.delay_ms:
                injected.append(elapsed)
                time.sleep(args.delay_ms / 1000)

        checked = CheckedPublisher(NS(publish=publish), NS(revision=0, check=lambda: pump(0.001)))
        drive.player = NS(arm={"right": checked}, scene_resumes=0, feedback_stamp=0)
        drive.poll = poll
        outcome = "complete"
        try:
            drive.follow_profile("right", path, tuple(path.curve(path.duration)), period=0.02, grid=True)
        except FixedSpanLag as exc:
            outcome = str(exc)
        pump(0.55)
        origin = sent[0][0]
        idx = [r for r in states if r[0] >= origin]
        times = np.array([(r[0] - origin) * 1e-9 for r in idx])
        refs = np.array([r[1] for r in idx])
        observed = np.array([r[2] for r in idx])
        cruising = (times < min(path.duration, sent[-1][1])) & (times > 0.02)
        err = np.max(abs(refs[cruising] - path.curve(times[cruising])[:, 7:14]), axis=1)
        summary = dict(
            outcome=outcome,
            delay_ms=args.delay_ms,
            injected_at=injected,
            old=args.fixed_horizon,
            states=len(idx),
            sent=len(sent),
            observed_topic=len(heard),
            last_send_s=sent[-1][1],
            gap_ms=float(np.max(np.diff([s[1] for s in sent])) * 1000),
            peak_reference_error=float(max(err)),
            peak_mock_lag=float(np.max(abs(refs - observed))),
            park_gap=float(np.max(abs(observed[-1] - cfg.right_park))),
            final_feedback_speed=float(np.max(abs(np.asarray(idx[-1][3])))),
            final_reference=refs[-1].tolist(),
        )
        print("PROBE", json.dumps(summary), flush=True)
        require(not args.delay_ms or injected, "The OS missed the selected injection tick")
        require(summary["final_feedback_speed"] <= .03, "Mock did not settle")
        require(outcome != "complete" or summary["park_gap"] < 1e-6, "Mock endpoint did not settle")
        node.destroy_node()
        rclpy.try_shutdown()
    finally:
        if ctrl.poll() is None:
            ctrl.send_signal(signal.SIGINT)
            ctrl.wait(timeout=6)


if __name__ == "__main__":
    run()
