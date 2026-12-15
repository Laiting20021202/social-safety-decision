"""Networkless MoveIt -> checked FollowJointTrajectory -> Humble GenericSystem test."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from types import SimpleNamespace as NS
from xml.etree import ElementTree as ET

from action_msgs.msg import GoalStatus
from active.client import planning
from fixed_empty import OPEN, SHELF, EmptyTransfer, transit, verify_route
from fixed_isaac_motion import ObstacleTopic, Recording
from fixed_moveit import MoveItExecution, RIGHT, whole_trajectory
from native import BROADCAST, TYPE, Native, control_topic
import numpy as np
import rclpy
from route import ARM, CONTROLLER, FINGER, JOINTS, LEFT_FINGER, joint_limits
from std_msgs.msg import Bool
from trajectory_profile import Profile
import yaml

NSPACE = "/openarm_dev_lab"
PARK = (-.00007322180383742881, .03746885133661243, -.004465833610713156, .012655215744766572,
        .007847082591663963, -.007374687818613379, -.013848427221357209)


def require(value, text):
    if not value:
        raise RuntimeError(text)


def controller_config(xml, positions):
    root = ET.fromstring(xml)
    for component in root.findall("ros2_control"):
        hardware = component.find("hardware")
        hardware.clear()
        ET.SubElement(hardware, "plugin").text = "mock_components/GenericSystem"
        for j in component.findall("joint"):
            j.find("state_interface[@name='position']/param[@name='initial_value']").text = str(positions[j.get("name")])
    require([p.text for p in root.findall(".//plugin")] == ["mock_components/GenericSystem"]*2, "Physical plugin")
    model = ET.tostring(root, encoding="unicode")
    params = {"update_rate": 100, "robot_description": model}
    config = {NSPACE + "/controller_manager": {"ros__parameters": params}}
    for controller, kind in TYPE.items():
        params[controller] = {"type": kind}
    for side, name in CONTROLLER.items():
        config[NSPACE + "/" + name] = {"ros__parameters": {
            "joints": list(ARM[side]), "command_interfaces": ["position"],
            "state_interfaces": ["position", "velocity"], "state_publish_rate": 100.,
            "constraints": {"goal_time": 15., "stopped_velocity_tolerance": .03,
                            **{n: {"trajectory": .50, "goal": .05} for n in ARM[side]}}}}
        config[NSPACE + "/" + side + "_gripper_controller"] = {"ros__parameters": {
            "joints": [FINGER if side == "right" else LEFT_FINGER], "interface_name": "position"}}
    return model, config


def probe(folder, path, args, initial):
    node = Native(False, ros_only=True, control_namespace=NSPACE)
    node.stage = "mock_moveit"
    node.empty_cycle = True
    interlock = ObstacleTopic(node)
    topic = control_topic(node, f"/{RIGHT}/joint_trajectory")
    seen = set()
    triggered = False
    started = None

    def poll():
        nonlocal triggered, started
        interlock.check()
        require(node.count_publishers(topic) == 0, "Unexpected arm topic publisher")
        _, q, v = node.state()
        require(max(abs(a-b) for a,b in zip(q[:7], initial[:7])) < 1e-6, "Left arm moved")
        require(abs(q[-1]-initial[-1]) < 1e-6, "Gripper moved")
        status = node.goals.get(RIGHT)
        if status:
            for item in status.status_list:
                if item.status == GoalStatus.STATUS_EXECUTING:
                    seen.add(bytes(item.goal_info.goal_id.uuid).hex())
                    if started is None:
                        started = time.monotonic()
        if started and args.scenario != "complete" and not triggered and time.monotonic() - started > args.after:
            triggered = True
            if args.scenario == "obstacle":
                interlock.receive(Bool(data=True))
                interlock.check()
            if args.scenario == "stall":
                time.sleep(.30)
            if args.scenario == "disconnect":
                execute.pipe.close()
                time.sleep(.20)
            if args.scenario == "delay":
                time.sleep(.10)
        return q, v

    try:
        node.pump(.8)
        node.ready()
        drive = NS(node=node, poll=poll, verify_stream_start=poll)
        with closing(MoveItExecution(node, folder)) as execute:
            execute.start(poll)
            failure = None
            try:
                execute.execute(drive, path, transit=not args.short)
            except (RuntimeError, OSError) as exc:
                failure = str(exc)
            node.pump(.4)
            _, q, v = node.state()
            require(triggered == (args.scenario != "complete"), "Injection did not run")
            require(RIGHT in node.goals, f"No JTC goal / {failure}")
            status = {bytes(s.goal_info.goal_id.uuid).hex(): s.status for s in node.goals[RIGHT].status_list}
            require(len(seen) == 1 and len(status) == 1 and set(status) == seen, "Unexpected JTC goals")
            terminal = next(iter(status.values()))
            gap = float(max(abs(path.curve(path.duration)[7:14] - q[7:14])))
            require(terminal == (GoalStatus.STATUS_CANCELED if args.scenario in ("obstacle", "stall", "disconnect")
                                 else GoalStatus.STATUS_SUCCEEDED), f"Unexpected JTC status {status} / {failure}")
            require((failure is None and gap < 1e-6) if terminal == GoalStatus.STATUS_SUCCEEDED
                    else (triggered and failure and gap > .0001), "Unexpected completion")
            require(max(map(abs, v[:-1])) <= .03, "Arm did not settle")
            print("MOVEIT_PROBE", json.dumps(dict(scenario=args.scenario, duration=path.duration,
                  points=len(whole_trajectory(path).points), raw_topic_publishers=node.count_publishers(topic),
                  jtc_goals=len(seen), status=terminal, endpoint_gap=gap, stop=failure, injected=triggered)),
                  flush=True)
    finally:
        node.destroy_node()


def cycle(folder, xml, initial):
    """Exercise unchanged gripper gates with ideal joint-state feedback in place of physical CAN."""
    archive = Path("/validation.zip")
    config = Recording(archive)
    config.verify_robot(xml)
    verify_route(config, archive, "flow", live_xml=xml)
    node = Native(False, ros_only=True, control_namespace=NSPACE)
    node.limits, node.xml = config.limits, (folder / "native.urdf").read_text()
    stop = ObstacleTopic(node)
    seen = set()
    topic = control_topic(node, f"/{RIGHT}/joint_trajectory")

    def mock_wire(*, enabled):
        require(enabled and node.count_publishers(topic) == 0, "Unexpected raw arm publisher")
        stamp, q, _ = node.state()
        require(max(abs(a-b) for a, b in zip(q[:7], initial[:7])) < 1e-6, "Left arm moved")
        left = node.last[1]
        values = (*q, left.position[left.name.index(LEFT_FINGER)])
        return {n: (stamp * 1e-9, v, 1, 0.) for n, v in zip((*JOINTS, LEFT_FINGER), values, strict=True)}

    def observe():
        if RIGHT in node.goals:
            seen.update(bytes(s.goal_info.goal_id.uuid).hex() for s in node.goals[RIGHT].status_list)

    try:
        node.pump(.8)
        node.wait_direct_ready()
        node.create_timer(.02, observe)
        joint_map = dict(zip(JOINTS, initial)) | {LEFT_FINGER: mock_wire(enabled=True)[LEFT_FINGER][1]}
        (folder / "request.json").write_text(json.dumps({**config.request, "active": True, "joints": joint_map}))
        with planning(folder, lambda: node.pump(.015), flow=True) as planner:
            drive = EmptyTransfer(node, config, planner, stop, initial, wire=NS(current=mock_wire), mode="flow")
            stop.player = drive.player
            with closing(MoveItExecution(node, folder)) as drive.execution:
                drive.execution.start(drive.poll)
                drive.execute_empty()
                q, _ = drive.poll()
                gap = float(max(abs(a-b) for a, b in zip(q[7:14], PARK)))
                require(len(seen) == 4 and gap < 1e-6 and abs(q[-1] - OPEN) <= .0005, "Unexpected cycle")
                result = dict(scenario="cycle", jtc_goals=len(seen), endpoint_gap=gap,
                              final_width_m=q[-1], sweep_requests=planner.sequence,
                              raw_topic_publishers=node.count_publishers(topic))
        require(drive.execution.move_group.returncode == 0 and drive.execution.guard.returncode == 0,
                "Execution process failed during shutdown")
        log = (folder / "planning.log").read_text()
        require("process has finished cleanly" in log and "process has died" not in log, "Planner shutdown failed")
        print("MOVEIT_PROBE", json.dumps(dict(result, clean_shutdown=True)))
    finally:
        node.destroy_node()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["complete", "obstacle", "stall", "delay", "disconnect"], default="complete")
    parser.add_argument("--after", type=float, default=1.)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--outbound", action="store_true")
    parser.add_argument("--cycle", action="store_true")
    args = parser.parse_args()
    require(os.environ.get("ROS_DOMAIN_ID") == "189" and os.environ.get("ROS_LOCALHOST_ONLY") == "1"
            and {n.name for n in Path("/sys/class/net").iterdir()} == {"lo"}, "Networkless test only")
    case = Path("/case")
    raw = json.loads((case / "actual-start.json").read_text())
    xml = (case / "native.urdf").read_text()
    require(hashlib.sha256(xml.encode()).hexdigest() == "0b520a6e3f58487b54811fb3f1b83c8fde9b5a3ad1151577c963152450fda5fb",
            "Wrong model")
    width = raw["arm"][-1] if args.outbound else .02558931560722258
    initial = (*raw["arm"][:7], *raw["right_ref"], width)
    if args.cycle:
        raw = json.loads(Path("/start.json").read_text())["start"]
        initial = tuple(raw["arm"])
    model, config = controller_config(xml, dict(zip(JOINTS, initial)) | {LEFT_FINGER: raw["left_finger"]})
    if args.cycle:
        path = None
    elif args.short:
        goal = list(initial)
        goal[7] += .025
        path = Profile(initial, [goal], stop_at_knots=True)
    else:
        path = transit(NS(right_park=PARK, limits=joint_limits(xml)), initial,
                       returning=not args.outbound, mode="flow")
        require(np.allclose(path.curve(path.duration)[7:14], SHELF if args.outbound else PARK), "Wrong endpoint")
    folder = Path("/tmp/moveit-probe")
    folder.mkdir()
    (folder / "native.urdf").write_text(model)
    (folder / "robot.srdf").write_bytes(Path("/robot.srdf").read_bytes())
    settings = folder / "mock.yaml"
    settings.write_text(yaml.safe_dump(config))
    control = "/opt/ros/humble/lib/controller_manager/"
    proc = subprocess.Popen([control+"ros2_control_node", "--ros-args", "--params-file", str(settings),
                             "-r", "__ns:="+NSPACE, "-r", "/joint_states:="+NSPACE+"/joint_states"])
    try:
        subprocess.run([control+"spawner", BROADCAST, *(n for n in TYPE if n != BROADCAST),
                        "-c", NSPACE+"/controller_manager", "--controller-manager-timeout", "8"],
                       check=True, timeout=25)
        rclpy.init()
        if args.cycle:
            cycle(folder, xml, initial)
        else:
            probe(folder, path, args, initial)
    finally:
        if (folder / "execution.log").exists():
            print((folder / "execution.log").read_text()[-9000:], flush=True)
        if (folder / "planning.log").exists():
            print((folder / "planning.log").read_text()[-1200:], flush=True)
        if rclpy.ok():
            rclpy.shutdown()
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
