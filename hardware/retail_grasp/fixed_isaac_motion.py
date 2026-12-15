"""Replay the tested Isaac take13 joint path on the attended New NUC."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import subprocess
import time
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Bool

from active.hand_stop import LiftHold
from active.pouch import corrected_grasp
from active.worker import grasp_transform
from fixed_motion import Drive, FINGER_TOL, PARK_TOL, SPEED_TOL, FixedSpanLag, FixedWaypointLag, live_session, stationary, straight_waypoints
from fixed_profile import CONTROL_NAMESPACE, OBSTACLE_TOPIC
from geometry import rigid
from motion import errors
from native import EMPTY_FEEDBACK_TIMEOUT, control_topic, feedback_sample, report
from route import ARM, CONTROLLER, ENCODER_TICK, JOINTS, LEFT_FINGER, PINCH, REST_ENCODER_BAND, SHELF, active_rest_target, joint_limits
from single.planner import Planning, dense
from tracking import EndpointCorrection, MAX_LEAD
from trajectory_profile import ARM_SPEED, BRAKE, HORIZON

PHASES = (
    ("left_observe", "left"), ("taught_start", "right"), ("right_approach", "right"),
    ("lift", "right"), ("left_shelf_view", "left"), ("carry_to_shelf", "right"),
    ("seat_on_shelf", "right"), ("press", "right"), ("withdraw_from_shelf", "right"),
    ("return_wrist", "right"), ("natural_rest", "left"),
)
TRANSITS = frozenset(("home_right", "home_left", "left_observe", "taught_start",
                      "left_shelf_view", "carry_to_shelf", "return_wrist", "natural_rest"))
EMPTY_OBSERVER_J2_TOL = .018


def recorded_knots(positions):
    """Retain recorded samples whenever their chord differs by one encoder count."""
    values = np.asarray(positions, dtype=float)
    keep = {0, len(values) - 1}
    pending = [(0, len(values) - 1)]
    while pending:
        a, b = pending.pop()
        if b - a < 2:
            continue
        samples = values[a + 1:b] - values[a]
        chord = values[b] - values[a]
        norm = chord @ chord
        fraction = np.zeros(len(samples)) if norm == 0 else np.clip(samples @ chord / norm, 0., 1.)
        error = np.max(np.abs(samples - fraction[:, None] * chord), axis=1)
        i = int(np.argmax(error))
        if error[i] > ENCODER_TICK:
            k = a + i + 1
            keep.add(k)
            pending.extend(((a, k), (k, b)))
    return tuple(tuple(values[i]) for i in sorted(keep))


class Recording:
    control_domain = 4
    control_namespace = CONTROL_NAMESPACE
    container = "openarm-dev-lab"
    buses = {"right": "can1", "left": "can2"}
    default_left = home_left = "isaac_start"

    def __init__(self, archive):
        self.reference_count = 0
        self.phases = {}
        readings = defaultdict(list)
        openings = defaultdict(list)
        with ZipFile(archive) as recording:
            member, = (name for name in recording.namelist()
                       if name.startswith("take13/direct-grasp-") and name.endswith("/request.json"))
            root = member.removesuffix("request.json")
            self.request = json.loads(recording.read(member))
            if self.request["scene"].get("fixture") != "x9-b3-037":
                raise ValueError("Expected the selected take13 grocery shelf")
            self.request["recorded_isaac_motion"] = True
            self.srdf = recording.read(root + "robot.srdf")
            self.recorded_urdf = recording.read(root + "native.urdf").decode()
            self.placed_pouch = None
            events = {}
            for raw in recording.read("take13/app.log").splitlines():
                if not raw.startswith(b"{"):
                    continue
                row = json.loads(raw)
                if row.get("event") in ("held_pouch_pose", "shelf_press"):
                    events[row["event"]] = row
            self.pouch_in_tool = rigid(events["held_pouch_pose"]["tip_from_pouch"]).tolist()
            nominal = grasp_transform(Planning.record())
            self.release_pouch = corrected_grasp(nominal, events["shelf_press"]["applied"], jaw_plane=True).tolist()
            with recording.open(root + "tracking.jsonl") as stream:
                for line in stream:
                    row = json.loads(line)
                    side, phase = row["side"], row["stage"].rsplit("/", 1)[-1]
                    by_name = dict(zip(row["names"], row["q_ref"], strict=True))
                    q = tuple(by_name[name] for name in ARM[side])
                    if not all(map(math.isfinite, q)):
                        raise ValueError("Nonfinite recorded joint position")
                    readings[phase, side].append(q)
                    self.reference_count += len(q)
                    if side == "right" and row.get("right_finger"):
                        openings[phase].append(row["right_finger"][1])
        joints = self.request["joints"]
        self.left = {self.home_left: tuple(joints[n] for n in ARM["left"])}
        self.right_park = tuple(joints[n] for n in ARM["right"])
        self.open_m = round(float(np.median(openings["right_approach"][-5:])), 4)
        self.release_m = round(float(np.median(openings["release_on_shelf"][-5:])), 4)
        for phase, side in PHASES:
            positions = readings[phase, side]
            if len(positions) < 2:
                raise ValueError("Missing recorded arm path for " + phase)
            self.phases[phase] = side, recorded_knots(positions)
        self.readings = readings

    def verify_robot(self, xml, *, physical=True):
        self.limits = joint_limits(xml)
        tree = ElementTree.fromstring(xml)
        for side, bus in self.buses.items():
            if physical:
                hardware = tree.find(f"./ros2_control[@name='openarm_{side}_hardware_interface']/hardware")
                if (hardware is None or hardware.findtext("plugin") != "openarm_hardware/OpenArm_v10HW"
                        or hardware.findtext("param[@name='can_interface']") != bus):
                    raise ValueError(f"Unexpected live hardware for {side} on {bus}")
            offset = 0 if side == "left" else 7
            lower, upper = np.asarray(self.limits[offset:offset + 7]).T
            initial = self.left[self.home_left] if side == "left" else self.right_park
            recorded = [q for (_, side_name), path in self.readings.items() if side_name == side for q in path]
            positions = np.asarray([initial, *recorded])
            if np.any(positions < lower - 1e-6) or np.any(positions > upper + 1e-6):
                raise ValueError(f"Recorded {side} path exceeds the selected robot's command limits")
            for phase, (moving_side, sample) in self.phases.items():
                if moving_side == side:
                    self.phases[phase] = side, tuple(map(tuple, np.clip(sample, lower, upper)))
        if not all(self.limits[-1][0] <= v <= self.limits[-1][1] for v in (self.open_m, self.release_m, PINCH)):
            raise ValueError("Recorded gripper openings exceed the selected robot's command limits")


class ObstacleTopic:
    """Default clear. A true message remains effective until an explicit false."""

    def __init__(self, node):
        self.node = node
        self.stopped = self.pending = False
        self.revision = 0
        node.create_subscription(Bool, OBSTACLE_TOPIC, self.receive,
                                 QoSProfile(depth=20, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def receive(self, message):
        self.stopped = message.data
        self.pending |= message.data

    def check(self):
        self.node.pump(.001)
        if not self.pending:
            return
        if getattr(self.node, "flow_goal", None) is not None:
            raise RuntimeError("Obstacle hold during a MoveIt trajectory. Cancel and revalidate from rest")
        report("fixed_obstacle_pause", stage=self.node.stage)
        brake_until = time.monotonic() + HORIZON + BRAKE
        while True:
            self.node.pump(.025)
            _, _, velocity = self.node.state()
            if (not self.stopped and time.monotonic() >= brake_until
                    and max(map(abs, velocity[:-1])) <= SPEED_TOL):
                break
        self.node.ready()
        self.pending = False
        self.revision += 1
        self.player.scene_resumes = self.revision
        report("fixed_obstacle_resume", stage=self.node.stage)


class RecordedDrive(Drive):
    arm_rate = 1.
    observer_rest = None

    def empty_observer(self):
        return self.node.stage == "left_observe" and getattr(self.node, "empty_cycle", False) is True

    def shoulder_settled(self, q, target):
        lo, hi = self.config.limits[1]
        return lo <= q[1] <= hi and abs(q[1] - target[1]) <= EMPTY_OBSERVER_J2_TOL

    def at_endpoint(self, q, v, target):
        if self.empty_observer():
            return (self.shoulder_settled(q, target)
                    and all(abs(q[i] - target[i]) <= PARK_TOL for i in range(14) if i != 1)
                    and max(map(abs, v[:-1])) <= SPEED_TOL)
        return stationary(q, v, target)

    def poll(self):
        q, v = super().poll()
        if self.observer_rest is not None:
            rest = self.observer_rest
            msg = self.node.last[1]
            finger = msg.position[msg.name.index(LEFT_FINGER)]
            if (max(abs(a-b) for a, b in zip(q[7:14], rest[7:14])) > PARK_TOL
                    or max(map(abs, v[7:14])) > SPEED_TOL or abs(q[-1]-rest[-1]) > FINGER_TOL
                    or not math.isfinite(finger) or abs(finger-self.left_finger) > FINGER_TOL):
                raise RuntimeError("Right arm or a gripper moved during the left observer trial")
        return q, v

    def validate(self, points, phase, *, loaded=False, placed=False):
        samples = np.asarray(list(points), dtype=float)
        lower = self.config.limits[-1][0]
        near_close = (samples[:, -1] >= lower - FINGER_TOL) & (samples[:, -1] < lower)
        samples[near_close, -1] = lower
        path = samples.tolist()

        def poll():
            revision = self.interlock.revision
            self.poll()
            return revision != self.interlock.revision

        pouch = self.config.release_pouch if phase in ("seat_on_shelf", "press", "release") else self.config.pouch_in_tool
        revision = self.interlock.revision
        try:
            checked = self.planner.request(
                dict(op="recorded_validate", q=path[0], phase=phase, points=path,
                     pouch_in_tool=pouch if loaded else None,
                     placed_pouch=self.config.placed_pouch if placed else None), poll)
        except ValueError:
            if revision != self.interlock.revision:
                return
            raise
        report("fixed_route_checked", phase=phase, samples=checked["checked"])

    def validate_arm_path(self, points, phase):
        # The recorded pickup models the carried pouch after it clears the feed fixture.
        self.validate(dense(np.asarray(points), .005), phase,
                      loaded=self.player.grip is not None and phase != "lift",
                      placed=self.placed and phase != "withdraw_from_shelf")

    def observer_reference(self, pose):
        """Read the stationary JTC position that is currently supporting the left arm."""
        return RecordedDrive.hold_reference(self, pose, "left")

    def hold_reference(self, pose, side):
        controller = CONTROLLER[side]
        topic = control_topic(self.node, f"/{controller}/controller_state")
        self.node.direct_endpoint(self.node.get_publishers_info_by_topic(topic), controller, topic)
        _, state = feedback_sample(self.node.controller_states[controller],
                                   self.node.get_clock().now().nanoseconds, topic, remote=True)
        names, ref = list(state.joint_names), state.reference
        if (sorted(names) != sorted(ARM[side])
                or any(len(v) != 7 or not all(map(math.isfinite, v))
                       for v in (ref.positions, ref.velocities, state.feedback.positions))
                or max(map(abs, ref.velocities)) > .001):
            raise RuntimeError(f"{side} controller has no stationary seven-joint reference")
        offset = 0 if side == "left" else 7
        order = [names.index(name) for name in ARM[side]]
        if any(abs(state.feedback.positions[j] - pose[i+offset]) > REST_ENCODER_BAND for i, j in enumerate(order)):
            raise RuntimeError(f"{side} controller and encoders disagree at the hold")
        start = (*pose[:offset], *(ref.positions[j] for j in order), *pose[offset+7:])
        if errors(pose, start)[0] >= MAX_LEAD:
            raise RuntimeError(f"{side} holding reference exceeds the feedback lead limit")
        return start

    def observer_start(self, pose, command, expected=None):
        revision = self.interlock.revision
        held = self.observer_reference(pose)
        if expected is not None and max(abs(a-b) for a, b in zip(held[:7], expected[:7])) > REST_ENCODER_BAND:
            raise RuntimeError("Left observer holding reference changed before correction")
        self.validate_arm_path([pose, command], "left_observe")
        if held[:7] != tuple(pose[:7]):
            self.validate_arm_path([held, command], "left_observe")
        current, speed = self.poll()
        if revision != self.interlock.revision:
            raise LiftHold("Recheck the left observer reference after the obstacle hold")
        if (errors(current, pose)[0] > REST_ENCODER_BAND or abs(current[-1]-pose[-1]) > FINGER_TOL
                or max(map(abs, speed[:-1])) > SPEED_TOL
                or errors(self.observer_reference(current), held)[0] > REST_ENCODER_BAND):
            raise RuntimeError("Left observer moved while checking its holding reference")
        return held

    def span(self, side, start, goal):
        phase = self.node.stage
        cap = ARM_SPEED * (self.arm_rate if phase in TRANSITS else 1.)
        observer = side == "left" and phase == "left_observe"
        if observer:
            pose, speed = self.poll()
            if not self.at_endpoint(pose, speed, start) or abs(pose[-1] - start[-1]) > FINGER_TOL:
                raise RuntimeError("Left observer span has no measured stationary start")
            start = self.observer_start(pose, goal)
            # A buffered stop or the preceding trim can already hold this knot.
            # Publishing its untrimmed reference would unload the shoulder.
            if self.empty_observer() and self.at_endpoint(pose, speed, goal):
                revision = self.interlock.revision
                self.endpoint(goal, finger=True)
                held, velocity = self.poll()
                if revision != self.interlock.revision:
                    raise LiftHold("Recheck the held observer waypoint after the obstacle hold")
                if not self.at_endpoint(held, velocity, goal) or abs(held[-1] - goal[-1]) > FINGER_TOL:
                    raise FixedWaypointLag("Left observer moved after the measured hold")
                if errors(self.observer_reference(held), start)[0] > REST_ENCODER_BAND:
                    raise FixedWaypointLag("Left observer reference changed during the measured hold")
                self.player.command = start
                report("recorded_observer_held", measured_rad=held[1], target_rad=goal[1],
                       reference_rad=start[1], feedback_stamp_ns=self.player.feedback_stamp)
                return True
        try:
            self.play_segment(side, start, goal, arm_speed=cap)
            return False
        except FixedWaypointLag as exc:
            if phase == "supported_home":
                raise
            lag = exc

        return self.correct_endpoint(side, goal, phase, lag)

    def play_segment(self, side, start, goal, **kwargs):
        super().span(side, start, goal, **kwargs)

    def correct_endpoint(self, side, goal, phase, lag):
        observer = side == "left" and phase == "left_observe"
        active = range(7) if side == "left" else range(7, 14)
        offsets = [0.] * 14
        correction = EndpointCorrection()
        previous = goal
        for _ in range(3):
            pose, speed = self.poll()
            if max(map(abs, speed[:-1])) > SPEED_TOL or abs(pose[-1] - goal[-1]) > FINGER_TOL:
                raise lag
            nominal = tuple(want if i in active else pose[i] for i, want in enumerate(goal))
            if any(abs(a - b) > PARK_TOL for i, (a, b) in enumerate(zip(pose[:-1], goal[:-1])) if i not in active):
                raise lag
            trim_goal = nominal
            if self.empty_observer() and self.shoulder_settled(pose, nominal):
                trim_goal = (nominal[0], pose[1], *nominal[2:])
            updated = correction.step(trim_goal, pose, offsets, self.config.limits, tolerance=PARK_TOL)
            axes = [i for i in active if updated[i] != offsets[i]]
            if not axes:
                raise lag
            command = (*[nominal[i] + updated[i] for i in range(14)], pose[-1])
            begin = pose
            if observer:
                begin = self.observer_start(pose, command, expected=previous)
            else:
                revision = self.interlock.revision
                self.validate_arm_path([pose, command], phase)
                current, velocity = self.poll()
                if revision != self.interlock.revision:
                    raise LiftHold("Recheck the tracking correction after the obstacle hold")
                if (errors(current, pose)[0] > REST_ENCODER_BAND or abs(current[-1] - pose[-1]) > FINGER_TOL
                        or max(map(abs, velocity[:-1])) > SPEED_TOL):
                    raise lag
            report("recorded_endpoint_trim", phase=phase,
                   joints={JOINTS[i]: {"target_rad": goal[i], "measured_rad": pose[i], "command_rad": command[i]}
                           for i in axes})
            self.player.command = begin
            try:
                self.play_segment(side, begin, command, settle_at=goal)
                return True
            except FixedWaypointLag as exc:
                lag = exc
                offsets = updated
                previous = command
        raise lag

    def wait_buffered_hold(self):
        brake_until = time.monotonic() + HORIZON + BRAKE
        stable_since = None
        while time.monotonic() < brake_until + 2.:
            self.node.pump(.025)
            _, velocity = self.poll()
            now = time.monotonic()
            if now < brake_until or max(map(abs, velocity[:-1])) > SPEED_TOL:
                stable_since = None
                continue
            stable_since = now if stable_since is None else stable_since
            if now - stable_since >= .25:
                return True
        return False

    def move(self, side, targets, phase):
        self.node.stage = phase
        part = slice(0, 7) if side == "left" else slice(7, 14)
        if phase in TRANSITS:
            targets = straight_waypoints(self.poll()[0][part], targets)
        recoveries = 0
        index = 0
        while index < len(targets):
            q, _ = self.poll()
            revision = self.interlock.revision
            remaining = [(*p, *q[7:]) if side == "left" else (*q[:7], *p, q[-1]) for p in targets[index:]]
            points = [q, *remaining]
            self.validate_arm_path(points, phase)
            current, velocity = self.poll()
            if revision != self.interlock.revision:
                continue
            if not stationary(current, velocity, q) or abs(current[-1] - q[-1]) > FINGER_TOL:
                raise RuntimeError("Joint feedback shifted while checking the recorded path")
            self.player.command = q
            for start, goal in zip(points[:-1], remaining, strict=True):
                corrected = False
                try:
                    if max(abs(a-b) for a,b in zip(start[part], goal[part])) >= ENCODER_TICK:
                        corrected = self.span(side, start, goal)
                except LiftHold:
                    break
                except FixedSpanLag:
                    if phase not in TRANSITS or recoveries >= 2 or not self.wait_buffered_hold():
                        raise
                    recoveries += 1
                    self.arm_rate = min(1., self.arm_rate * .75)
                    report("recorded_retime_from_feedback", phase=phase, arm_rate=self.arm_rate)
                    break
                index += 1
                if corrected:
                    break

    def opening(self, opening, phase, *, checked=False, loaded=False):
        while True:
            revision = self.interlock.revision
            q, _ = self.poll()
            self.player.command = (*q[:-1], max(q[-1], self.config.limits[-1][0]))
            self.validate(np.linspace(q, (*q[:-1], opening), 24), phase,
                          loaded=loaded, placed=self.placed)
            current, speed = self.poll()
            if revision != self.interlock.revision:
                continue
            if not stationary(current, speed, q) or abs(current[-1] - q[-1]) > FINGER_TOL:
                raise RuntimeError("Measured pose changed during gripper validation")
            if phase == "release":
                self.player.grip = None
            try:
                super().opening(opening, phase, checked=True)
                return
            except LiftHold:
                continue

    def correct_start(self):
        limits = self.config.limits[:-1]
        lower, upper = np.asarray(limits).T
        while True:
            first, velocity = self.poll()
            self.node.pump(.05)
            raw, speed = self.poll()
            if max(map(abs, (*velocity[:-1], *speed[:-1]))) > SPEED_TOL:
                raise RuntimeError("Both arms must be stationary at the attended start")
            changed = [i for i, v in enumerate(raw[:-1]) if not lower[i] <= v <= upper[i]]
            if not changed:
                return
            target = active_rest_target(raw[:-1], limits, previous=first[:-1])
            index = changed[0]
            side = "left" if index < 7 else "right"
            arm = slice(0, 7) if side == "left" else slice(7, 14)
            goal = list(raw)
            goal[arm] = target[arm]
            self.node.stage = "supported_home"
            revision = self.interlock.revision
            # Query the geometry with the actual small overrun. JTC waypoints are legal.
            self.validate(dense(np.asarray([raw, goal]), .002), self.node.stage)
            live, v = self.poll()
            if revision != self.interlock.revision:
                continue
            if (max(abs(a-b) for a,b in zip(raw[:-1], live[:-1])) > ENCODER_TICK
                    or max(map(abs, v[:-1])) > SPEED_TOL):
                raise RuntimeError("Supported pose changed during the inward sweep check")
            command = (*np.clip(raw[:-1], lower, upper), raw[-1])
            command_goal = (*np.clip(goal[:-1], lower, upper), raw[-1])
            self.player.command = command
            try:
                self.span(side, command, command_goal)
            except LiftHold:
                continue
            deadline = time.monotonic() + 3.
            within_since = None
            axes = [i for i in changed if i in range(*arm.indices(14))]
            while time.monotonic() < deadline:
                measured, v = self.poll()
                if all(lower[i] <= measured[i] <= upper[i] for i in axes) and max(map(abs, v[:-1])) <= SPEED_TOL:
                    stamp = self.player.feedback_stamp
                    if within_since is None:
                        within_since = stamp
                    if stamp - within_since >= 300_000_000:
                        break
                else:
                    within_since = None
                self.node.pump(.025)
            else:
                detail = ", ".join(
                    f"{JOINTS[i]} measured {measured[i]:+.6f}, target {command_goal[i]:+.6f}, "
                    f"allowed [{lower[i]:.6f}, {upper[i]:.6f}] rad"
                    for i in axes)
                raise RuntimeError("Supported correction did not settle inside limits for 300 ms. " + detail)

    def release(self, withdrawal, *, carrying):
        while True:
            q, _ = self.poll()
            revision = self.interlock.revision
            if carrying:
                frames = self.model.frames(dict(zip(JOINTS, q)) | {LEFT_FINGER: self.left_finger})
                tool = np.linalg.solve(frames["openarm_body_link0"], frames[SHELF["tip_link"]])
                pouch = tool @ self.config.release_pouch
                center = pouch[:3, 3]
                half = np.abs(pouch[:3, :3]) @ [.020, .075, .100] + .010
                self.config.placed_pouch = [(center - half).tolist(), (center + half).tolist()]
            opening = (*q[:-1], self.config.release_m)
            retreat = [opening, *((*q[:7], *right, opening[-1]) for right in withdrawal)]
            self.validate(dense(np.asarray(retreat), .005), "withdraw_from_shelf")

            right_return = self.config.phases["return_wrist"][1]
            left_return = self.config.phases["natural_rest"][1]
            back = [retreat[-1], *((*q[:7], *right, opening[-1]) for right in right_return),
                    *((*left, *right_return[-1], opening[-1]) for left in left_return)]
            self.validate(dense(np.asarray(back), .005), "return_after_release", placed=carrying)
            if revision == self.interlock.revision:
                break
        self.opening(self.config.release_m, "release", loaded=carrying)
        if carrying:
            self.placed = True
            self.mark_grip(self.poll()[0])

    def execute_observer(self, waypoint):
        rest, speed = self.poll()
        if max(map(abs, speed[:-1])) > SPEED_TOL:
            raise RuntimeError("Both arms must be stationary before the left observer trial")
        self.observer_rest = tuple(rest)
        side, route = self.config.phases["left_observe"]
        self.move(side, route[:waypoint], "left_observe")
        goal = (*route[waypoint-1], *rest[7:])
        revision = self.interlock.revision
        self.endpoint(goal, finger=True)
        actual, speed = self.poll()
        if (revision != self.interlock.revision or not stationary(actual, speed, goal)
                or abs(actual[-1] - goal[-1]) > FINGER_TOL):
            raise FixedWaypointLag("Left observer endpoint changed after the measured hold")
        report("left_observer_trial_complete", waypoint=waypoint, target_rad=goal[:7], measured_rad=actual[:7],
               max_error_rad=errors(actual, goal)[0], feedback_stamp_ns=self.player.feedback_stamp)

    def execute(self, payload="package"):
        carrying = payload == "package"
        self.node.empty_cycle = payload == "empty"
        report("recorded_cycle_start", payload=payload, feedback_timeout_ms=(
            round(1000 * EMPTY_FEEDBACK_TIMEOUT) if self.node.empty_cycle else 250))
        self.correct_start()
        self.move("right", [self.config.right_park], "home_right")
        self.move("left", [self.config.left[self.config.home_left]], "home_left")
        report("fixed_home_ready", left_pose=self.config.home_left)
        for phase, (side, path) in self.config.phases.items():
            if phase == "right_approach":
                self.opening(self.config.open_m, "open_for_pickup")
            if phase == "lift":
                self.node.stage = "grasp"
                while True:
                    q, _ = self.poll()
                    revision = self.interlock.revision
                    self.validate(np.linspace(q, (*q[:-1], PINCH), 24), "grasp")
                    current, speed = self.poll()
                    if revision == self.interlock.revision:
                        if not stationary(current, speed, q) or abs(current[-1] - q[-1]) > FINGER_TOL:
                            raise RuntimeError("Pickup pose changed during gripper validation")
                        break
                self.player.packet = 1
                self.player.close_at_pickup(payload)
                if carrying:
                    self.mark_grip()
                else:
                    self.endpoint((*current[:-1], PINCH), finger=True)
                    report("recorded_empty_pinch", measured_m=self.node.finger_sample[1])
            if phase == "withdraw_from_shelf":
                self.release(path, carrying=carrying)
            self.move(side, path, phase)
        report("fixed_place_complete" if carrying else "recorded_empty_cycle_complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isaac-recording", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="Check the recorded inputs without publishing commands")
    trial = parser.add_mutually_exclusive_group()
    trial.add_argument("--observer-waypoint", type=int, metavar="N",
                       help="Run only the left observation route through waypoint N (one-based) and hold")
    trial.add_argument("--payload", choices=("package", "empty"), default="package",
                       help="Run one recorded cycle with a pouch (default) or verify an empty pinch")
    parser.add_argument("--on-nuc", action="store_true",
                        help="Keep the attended empty cycle and feedback loop in the lab container")
    parser.add_argument("--empty-stream", choices=("steady", "fast-return", "flow"),
                        help="Use the right-only, camera-free take13 empty transfer on the lab NUC")
    parser.add_argument("--arm-rate", type=float, default=1.,
                        help="Transit velocity cap multiplier from 1 to 5. Acceleration and jerk retain their base limits.")
    args = parser.parse_args()
    if not 1. <= args.arm_rate <= 5.:
        parser.error("--arm-rate must be between 1 and 5")
    if args.observer_waypoint is not None and args.arm_rate != 1.:
        parser.error("--observer-waypoint uses the base transit rate")
    if args.on_nuc and (args.payload != "empty" or args.arm_rate != 1.):
        parser.error("--on-nuc requires --payload empty at base speed")
    if args.empty_stream and not args.on_nuc:
        parser.error("--empty-stream requires --on-nuc --payload empty")
    config = Recording(args.isaac_recording)
    config.verify_robot(config.recorded_urdf, physical=False)
    if args.empty_stream:
        from fixed_empty import verify_route
        verify_route(config, args.isaac_recording, args.empty_stream)
        config.empty_stream = args.empty_stream
    observer_route = config.phases["left_observe"][1]
    if args.observer_waypoint is not None and not 1 <= args.observer_waypoint <= len(observer_route):
        parser.error(f"--observer-waypoint must be between 1 and {len(observer_route)}")
    if args.check:
        print(f"Take13 limits checked for {config.reference_count:,} recorded joint samples.")
        if args.empty_stream:
            from fixed_empty import CLOSED, OPEN, PICK, SHELF, transit
            print("Right only, empty, left held, no vision. Archive and offline bounds only.")
            if args.empty_stream == "flow":
                print("MoveIt ExecuteTrajectory, one complete goal per arm segment. Gripper feedback gates retained.")
            for returning, arm, finger in [(False, PICK, CLOSED), (True, SHELF, OPEN)]:
                q = (*config.left[config.home_left], *arm, finger)
                leg = transit(config, q, returning=returning, mode=args.empty_stream)
                if args.empty_stream == "flow":
                    from fixed_moveit import whole_trajectory
                    print("return" if returning else "outbound", round(leg.duration, 3), "s nominal,",
                          len(whole_trajectory(leg).points), "timed points in one MoveIt goal,",
                          sum(len(points) for _, points in leg.sample_batches()), "offline sweep states")
                    continue
                print("return" if returning else "outbound", round(leg.duration, 3), "s nominal,",
                      sum(len(points) for _, points in leg.sample_batches()), "states including finite stops")
            return
        print("Recorded arm waypoints:", {phase: len(path) for phase, (_, path) in config.phases.items()})
        print(f"Transit velocity cap: {ARM_SPEED * args.arm_rate:.3f} rad/s")
        if args.observer_waypoint is not None:
            print(f"Left arm only, hold at left_observe waypoint {args.observer_waypoint}:",
                  observer_route[args.observer_waypoint-1])
        elif args.payload == "empty":
            print("One empty-gripper cycle with measured closure, shelf opening and return.")
        return
    if args.on_nuc:
        from fixed_nuc import launch
        launch(config, args.isaac_recording)
        return
    with live_session(config, ObstacleTopic) as (node, planner, stop, q):
        drive = RecordedDrive(node, config, planner, stop, q,
                              arm_sides=("left",) if args.observer_waypoint is not None else ("left", "right"))
        drive.arm_rate = args.arm_rate
        stop.player = drive.player
        report("recorded_motion_enabled", topic=OBSTACLE_TOPIC, default="continue")
        if args.observer_waypoint is not None:
            drive.execute_observer(args.observer_waypoint)
        else:
            drive.execute(args.payload)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, RuntimeError, ValueError, OSError, KeyError, BadZipFile, subprocess.SubprocessError) as exc:
        report("fixed_motion_stopped", reason=str(exc) or "operator interrupted")
        raise SystemExit(1) from None
