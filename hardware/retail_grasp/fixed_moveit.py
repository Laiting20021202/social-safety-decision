"""Run a checked, complete right-arm trajectory through a private MoveIt execution instance."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import uuid

from action_msgs.msg import GoalStatus
from action_msgs.srv import CancelGoal
from ament_index_python.packages import get_package_prefix
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import MoveItErrorCodes
import numpy as np
from rclpy.action import ActionClient
from std_msgs.msg import String
import yaml

from fixed_motion import SPEED_TOL
from fixed_moveit_guard import fingerprint, send
from native import control_topic, feedback_sample, report
from route import ARM, CONTROLLER
from tracking import MAX_LEAD, PAUSE_LEAD, TrackingProgress
from trajectory_profile import arm_window


RIGHT = CONTROLLER["right"]


def plugin_environment(package, library):
    # Humble can unload plugins while rclcpp still holds their callback
    # groups. Keep the library mapped until this move_group process exits.
    path = (Path(get_package_prefix(package)) / "lib" / library).resolve(strict=True)
    return {"LD_PRELOAD": (str(path) + " " + os.getenv("LD_PRELOAD", "")).rstrip()}


def planner_environment():
    return plugin_environment("moveit_ros_move_group", "libmoveit_move_group_default_capabilities.so")


def whole_trajectory(path):
    # The geometric waypoints omit the acceleration and cruise breakpoints.
    knots = [(t, *path.sample(t)) for t in path.curve.x]
    return arm_window(knots, 0, "right")


def execution_parameters(folder):
    return {
        "robot_description": (folder / "native.urdf").read_text(),
        "robot_description_semantic": (folder / "robot.srdf").read_text(),
        "planning_pipelines": ["ompl"], "default_planning_pipeline": "ompl",
        "ompl.planning_plugin": "ompl_interface/OMPLPlanner", "ompl.request_adapters": "",
        "allow_trajectory_execution": True,
        "disable_capabilities": "move_group/MoveGroupMoveAction",
        "moveit_manage_controllers": False,
        "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        "moveit_simple_controller_manager.controller_names": ["checked_right"],
        "moveit_simple_controller_manager.checked_right.type": "FollowJointTrajectory",
        "moveit_simple_controller_manager.checked_right.default": True,
        "moveit_simple_controller_manager.checked_right.action_ns": "follow_joint_trajectory",
        "moveit_simple_controller_manager.checked_right.joints": list(ARM["right"]),
        # Match the qualified supporting reference. Never reset to an unloaded
        # encoder angle and never disable the independent measured-start gate.
        "trajectory_execution.allowed_start_tolerance": float(PAUSE_LEAD),
        "trajectory_execution.execution_velocity_scaling": 1.0,
    }


class MoveItExecution:
    def __init__(self, node, folder):
        self.node, self.folder = node, Path(folder)
        self.prefix = control_topic(node, "/flow_" + uuid.uuid4().hex)
        self.target = control_topic(node, "/" + RIGHT + "/follow_joint_trajectory")
        self.pipe = self.guard = self.move_group = self.log = None
        self.client = self.cancel = self.stop_event = None
        self.uid = None

    def start(self, poll):
        from fixed_moveit_guard import __file__ as guard_file

        parameters = self.folder / "execution.yaml"
        parameters.write_text(yaml.safe_dump({"/**": {"ros__parameters": execution_parameters(self.folder)}}))
        self.log = (self.folder / "execution.log").open("x")
        channels = dict(stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        self.pipe, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self.pipe.setblocking(False)
        with child:
            self.guard = subprocess.Popen([sys.executable, "-u", guard_file, str(child.fileno()), self.prefix,
                                           self.target], pass_fds=(child.fileno(),), **channels)
        joints = control_topic(self.node, "/joint_states")
        binary = Path(get_package_prefix("moveit_ros_move_group")) / "lib/moveit_ros_move_group/move_group"
        plugin = plugin_environment("moveit_simple_controller_manager", "libmoveit_simple_controller_manager.so")
        self.move_group = subprocess.Popen(
            [str(binary), "--ros-args", "-r", "__ns:=" + self.prefix, "-r", "joint_states:=" + joints,
             "-r", "/joint_states:=" + joints, "--params-file", str(parameters)], env={**os.environ, **plugin}, **channels)
        self.client = ActionClient(self.node, ExecuteTrajectory, self.prefix + "/execute_trajectory")
        self.stop_event = self.node.create_publisher(String, self.prefix + "/trajectory_execution_event", 1)
        self.cancel = self.node.create_client(CancelGoal, self.target + "/_action/cancel_goal")
        deadline = time.monotonic() + 20.
        ready = False
        while time.monotonic() < deadline:
            self.node.pump(.01)
            poll()
            for event in self.events():
                ready |= event[0] == "ready"
            if ready and self.client.server_is_ready() and self.cancel.service_is_ready():
                report("flow_moveit_ready", endpoint=self.prefix + "/execute_trajectory", controller=self.target)
                return
        raise RuntimeError("MoveIt execution or right-arm cancellation service unavailable")

    def events(self):
        if self.guard.poll() is not None or self.move_group.poll() is not None:
            raise RuntimeError("MoveIt or its right-arm guard exited")
        while True:
            try:
                data = self.pipe.recv(1024)
            except BlockingIOError:
                return
            if not data:
                raise RuntimeError("MoveIt guard disconnected")
            event = json.loads(data)
            if event[0] == "stop":
                raise RuntimeError(event[1])
            yield event

    def close(self):
        if self.pipe:
            self.pipe.close()
        if self.guard:
            # Closing the lease cancels any pending or accepted JTC goal. Never
            # kill a guard while it may still be waiting for the cancellation.
            try:
                self.guard.wait(timeout=3)
            except subprocess.TimeoutExpired:
                report("flow_guard_pending", pid=self.guard.pid)
        if self.move_group and self.move_group.poll() is None:
            self.move_group.terminate()
            try:
                self.move_group.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.move_group.kill()
                self.move_group.wait()
        if self.client:
            self.client.destroy()
        if self.log:
            self.log.close()

    def stop(self):
        # The Humble outer action cancel alone does not guarantee a JTC cancel.
        try:
            send(self.pipe, "stop")
        except OSError:
            self.pipe.close()
        request = CancelGoal.Request()
        request.goal_info.goal_id.uuid = list(bytes.fromhex(self.uid))
        self.cancel.call_async(request)
        self.stop_event.publish(String(data="stop"))
        deadline = time.monotonic() + 2.
        since = previous = None
        retry_at = time.monotonic() + .05
        while time.monotonic() < deadline:
            self.node.pump(.01)
            status = goal_status(self.node, self.uid)
            if status in (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING) and time.monotonic() >= retry_at:
                self.cancel.call_async(request)
                retry_at = time.monotonic() + .10
            if status not in (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_ABORTED, GoalStatus.STATUS_SUCCEEDED):
                continue
            try:
                stamp, _, velocity = self.node._read_state()
            except RuntimeError:
                since = None
                continue
            if max(map(abs, velocity[:-1])) <= SPEED_TOL:
                if since is None or not 0 <= stamp - previous <= 80_000_000:
                    since = stamp
                previous = stamp
                if stamp - since >= 250_000_000:
                    report("flow_stop_confirmed", goal_id=self.uid, status=status)
                    return
            else:
                since = None
        report("flow_stop_unconfirmed", goal_id=self.uid, operator_check_required=True)

    def execute(self, drive, path, *, transit):
        if self.uid is not None:
            raise RuntimeError("Another trajectory is still active")
        trajectory = whole_trajectory(path)
        drive.poll()
        self.node.ready()
        status_topic = self.target + "/_action/status"
        self.node.direct_endpoint(self.node.get_publishers_info_by_topic(status_topic), RIGHT, status_topic)
        if transit:
            drive.verify_stream_start()
        self.uid = uuid.uuid4().hex
        self.node.flow_goal = bytes.fromhex(self.uid)
        try:
            self.run_goal(drive, trajectory, path.duration, transit)
        except BaseException:
            self.stop()
            raise
        finally:
            self.node.flow_goal = None
            self.uid = None

    def run_goal(self, drive, trajectory, duration, transit):
        goal = ExecuteTrajectory.Goal()
        goal.trajectory.joint_trajectory = trajectory
        digest = fingerprint(trajectory)
        start = last_tick = time.monotonic()
        send(self.pipe, "arm", self.uid, digest, start)
        accepted = finished = None
        jtc_ok = False
        progress = TrackingProgress(following_shoulder=transit)
        while time.monotonic() - start < duration + 20.:
            self.node.pump(.005)
            drive.poll()
            check_feedback(self.node, progress)
            now = time.monotonic()
            if now - last_tick >= .02 and not jtc_ok:
                send(self.pipe, "tick", self.uid, now)
                last_tick = now
            for event in self.events():
                if event[1] != self.uid:
                    raise RuntimeError("Unexpected MoveIt guard goal")
                if event[0] == "armed":
                    if accepted is not None:
                        raise RuntimeError("Duplicate MoveIt submission")
                    accepted = self.client.send_goal_async(goal)
                elif event[0] == "sent":
                    report("flow_goal_sent", goal_id=self.uid, phase=self.node.stage,
                           points=len(trajectory.points), duration_s=duration, trajectory_sha256=digest)
                elif event[0] == "result":
                    if event[2:] != [GoalStatus.STATUS_SUCCEEDED, 0]:
                        raise RuntimeError(f"JTC execution failed {event[2:]}")
                    jtc_ok = True
            if accepted is not None and accepted.done() and finished is None:
                handle = accepted.result()
                if not handle.accepted:
                    raise RuntimeError("MoveIt rejected the trajectory")
                finished = handle.get_result_async()
            if finished is not None and finished.done():
                result = finished.result()
                if result.status != GoalStatus.STATUS_SUCCEEDED or result.result.error_code.val != MoveItErrorCodes.SUCCESS:
                    raise RuntimeError(f"MoveIt execution failed {result.status}/{result.result.error_code.val}")
                if jtc_ok and goal_status(self.node, self.uid) == GoalStatus.STATUS_SUCCEEDED:
                    report("flow_goal_complete", goal_id=self.uid, phase=self.node.stage)
                    return
        raise RuntimeError("Timed out waiting for MoveIt and JTC results")


def goal_status(node, uid):
    msg = node.goals.get(RIGHT)
    if msg is not None:
        for status in msg.status_list:
            if bytes(status.goal_info.goal_id.uuid).hex() == uid:
                return status.status
    return None


def check_feedback(node, progress):
    stamp, state = feedback_sample(node.controller_states[RIGHT], node.get_clock().now().nanoseconds,
                                   "right controller", remote=True)
    if tuple(state.joint_names) != ARM["right"]:
        raise RuntimeError("Wrong JTC joint order")
    ref = np.asarray(state.reference.positions)
    actual = np.asarray(state.feedback.positions)
    if actual.shape != (7,) or ref.shape != (7,) or not np.isfinite((ref, actual)).all():
        raise RuntimeError("Missing or invalid right controller feedback")
    error = abs(ref - actual)
    if (max(error) >= MAX_LEAD or
            progress.lagging(stamp * 1e-9, [0.]*7 + actual.tolist(), [0.]*7 + ref.tolist())):
        i = int(np.argmax(error))
        report("fixed_tracking_pause", phase=node.stage, joint=state.joint_names[i],
               measured_rad=float(actual[i]), desired_rad=float(ref[i]),
               error_rad=float(error[i]), feedback_stamp_ns=stamp)
        raise RuntimeError(f"MoveIt tracking lag at {state.joint_names[i]}: {error[i]:.5f} rad")
