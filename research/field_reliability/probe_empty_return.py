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
from fixed_empty import SHELF, transit
from fixed_motion import CheckedPublisher, Drive, FixedSpanLag
from rclpy.qos import qos_profile_sensor_data
from route import ARM, CONTROLLER, FINGER, joint_limits
from trajectory_msgs.msg import JointTrajectory


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def single_goal(node, side, path, pump, args):
    """Use the MoveIt controller interface directly, only in the isolated mock."""
    from action_msgs.msg import GoalStatus
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionClient
    from trajectory_profile import arm_window

    def wait(future, timeout):
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
        require(future.done(), "JTC action timeout")
        return future.result()

    client = ActionClient(node, FollowJointTrajectory, f"/{side}/follow_joint_trajectory")
    require(client.wait_for_server(timeout_sec=3), "No mock JTC action server")
    origin = node.get_clock().now().nanoseconds + 300_000_000
    points = [(t, *path.sample(t)) for t in path.curve.x]
    goal = FollowJointTrajectory.Goal(trajectory=arm_window(points, origin, "right"))
    handle = wait(client.send_goal_async(goal), 2)
    require(handle.accepted, "Mock controller rejected the trajectory")
    done = handle.get_result_async()
    def elapsed():
        return (node.get_clock().now().nanoseconds - origin) * 1e-9

    while elapsed() < args.at and not done.done():
        pump(.003)
    require(args.at <= elapsed() < args.at + .02 and not done.done(), "Missed the test point")
    injected = [elapsed()] if args.delay_ms else []
    time.sleep(args.delay_ms / 1000)
    cancel_at = elapsed() if args.cancel else None
    if args.cancel:
        response = wait(handle.cancel_goal_async(), 2)
        require([g.goal_id for g in response.goals_canceling] == [handle.goal_id], "Cancel rejected")
    result = wait(done, 3 if args.cancel else path.duration - args.at + 5)
    require(result.status == (GoalStatus.STATUS_CANCELED if args.cancel else GoalStatus.STATUS_SUCCEEDED),
            f"Unexpected action status {result.status}, {result.result.error_string}")
    client.destroy()
    return origin, injected, cancel_at


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixed-horizon", action="store_true", help="Use the previous constant 51.7 ms window for this comparison"
    )
    parser.add_argument("--delay-ms", type=int, choices=(0, 20, 35, 55, 100, 250), default=0)
    parser.add_argument("--one-goal", action="store_true", help="Send one mock FollowJointTrajectory goal")
    parser.add_argument("--site-yaml", type=Path, help="Pinned position-only JTC settings for the mock action")
    parser.add_argument("--cancel", action="store_true", help="Cancel the mock action after the injected delay")
    parser.add_argument("--flow", action="store_true", help="Use the rounded, constant-cruise profile")
    parser.add_argument("--outbound", action="store_true", help="Mount the saved stream-pause pickup as /case")
    parser.add_argument("--at", type=float, default=33.5, help="Test point on the 20 ms grid, in seconds")
    args = parser.parse_args()
    require(not (args.site_yaml or args.cancel) or args.one_goal, "Site and cancel probes require --one-goal")
    require(not (args.one_goal and args.fixed_horizon), "A single goal has no refresh horizon")
    require(not (args.flow and args.fixed_horizon), "The fixed lookahead comparison uses the original profile")
    require(not args.outbound or args.flow, "The pickup test is for the flow profile")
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
    initial = (*launch["arm"][:7], *launch["right_ref"], launch["arm"][-1] if args.outbound else 0.02558931560722258)
    cfg = NS(limits=joint_limits(xml), right_park=park)
    path = transit(cfg, initial, returning=not args.outbound, mode="flow" if args.flow else "fast-return")
    target_arm = SHELF if args.outbound else park
    if args.flow:
        digest = ("b093cffc1d2df9f82f4d83b517413d82130acda0af825d2c37ff3a75ff62ad92" if args.outbound else
                  "f4ebccb21b8c3065a26cdc4ebeb69f4325d8cdc9f3fb68aa434f9a40f18a71d4")
        require(hashlib.sha256((case / "actual-start.json").read_bytes()).hexdigest() == digest, "Wrong flow start")
    else:
        require(abs(path.duration - 76.56514651271193) < 1e-6, "Wrong right-arm incident")
    require(1 <= args.at <= path.duration - 1 and abs(args.at * 50 - round(args.at * 50)) < 1e-8,
            "Select a 20 ms test point inside the motion")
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
    if args.site_yaml:
        raw = args.site_yaml.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == "8b5b5a7ab17b48a6089fd0bcb12f68a502ab8d0938c142a34c51108adcb88a53",
                "Expected the controller YAML from openarm_dev c5dd41c")
        site = yaml.safe_load(raw)
        require(site["controller_manager"]["ros__parameters"]["update_rate"] == 100, "Wrong manager rate")
        config[side] = site[side]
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
                all(len(a) == 7 and np.isfinite(a).all() for a in (m.reference.positions, m.feedback.positions))
                and (len(m.feedback.velocities) == 7 and np.isfinite(m.feedback.velocities).all()
                     or args.site_yaml and len(m.feedback.velocities) == 0),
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
            if not injected and args.at <= elapsed < args.at + .02 and args.delay_ms:
                injected.append(elapsed)
                time.sleep(args.delay_ms / 1000)

        checked = CheckedPublisher(NS(publish=publish), NS(revision=0, check=lambda: pump(0.001)))
        drive.player = NS(arm={"right": checked}, scene_resumes=0, feedback_stamp=0)
        drive.poll = poll
        cancel_at = None
        outcome = "complete"
        if args.one_goal:
            origin, injected, cancel_at = single_goal(node, side, path, pump, args)
            if args.cancel:
                outcome = "canceled"
        else:
            try:
                drive.follow_profile("right", path, tuple(path.curve(path.duration)), period=0.02, grid=True)
            except FixedSpanLag as exc:
                outcome = str(exc)
            origin = sent[0][0]
        pump(0.55)
        idx = [r for r in states if r[0] >= origin]
        times = np.array([(r[0] - origin) * 1e-9 for r in idx])
        refs = np.array([r[1] for r in idx])
        observed = np.array([r[2] for r in idx])
        until = (cancel_at or path.duration) if args.one_goal else min(path.duration, sent[-1][1])
        cruising = (times < until) & (times > 0.02)
        err = np.max(abs(refs[cruising] - path.curve(times[cruising])[:, 7:14]), axis=1)
        tail = observed[times >= times[-1] - .25]
        require(len(tail) >= 5 and times[-1] > until + .2, "No settled feedback interval")
        require(np.any(times >= args.at) and (not args.delay_ms or injected), "Stopped before the injection point")
        summary = dict(
            outcome=outcome,
            profile="flow" if args.flow else "fast-return",
            destination="shelf" if args.outbound else "park",
            duration_s=path.duration,
            test_point_s=args.at,
            goals=int(args.one_goal),
            site_yaml=bool(args.site_yaml),
            cancel_requested_at=cancel_at,
            final_span_rad=float(np.ptp(tail, axis=0).max()),
            max_reference_delta_from_test_point_rad=float(abs(refs[times >= args.at] - path.curve(args.at)[7:14]).max()),
            delay_ms=args.delay_ms,
            injected_at=injected,
            old=args.fixed_horizon,
            states=len(idx),
            sent=len(sent),
            observed_topic=len(heard),
            last_send_s=sent[-1][1] if sent else None,
            gap_ms=float(np.max(np.diff([s[1] for s in sent])) * 1000) if len(sent) > 1 else None,
            peak_reference_error=float(max(err)),
            peak_mock_lag=float(np.max(abs(refs - observed))),
            park_gap=None if args.outbound else float(np.max(abs(observed[-1] - park))),
            endpoint_gap=float(np.max(abs(observed[-1] - target_arm))),
            final_feedback_speed=float(np.max(abs(np.asarray(idx[-1][3])))) if idx[-1][3] else None,
            final_reference=refs[-1].tolist(),
        )
        print("PROBE", json.dumps(summary), flush=True)
        require(summary["final_span_rad"] < 1e-6, "Mock position did not settle")
        if summary["final_feedback_speed"] is not None:
            require(summary["final_feedback_speed"] <= .03, "Mock did not settle")
        require(outcome != "complete" or summary["endpoint_gap"] < 1e-6, "Mock endpoint did not settle")
        node.destroy_node()
        rclpy.try_shutdown()
    finally:
        if ctrl.poll() is None:
            ctrl.send_signal(signal.SIGINT)
            ctrl.wait(timeout=6)


if __name__ == "__main__":
    run()
