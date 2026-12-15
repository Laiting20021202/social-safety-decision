"""Attended empty take13 transfer. The left arm keeps its existing support reference."""

import hashlib
import time
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from fixed_isaac_motion import RecordedDrive
from fixed_motion import (
    FINGER_TOL,
    SPEED_TOL,
    CheckedPublisher,
    Drive,
    FixedWaypointLag,
    stationary,
)
from fixed_stream import UPDATE, RightTransit, StationaryLeft
from grip import CLOSE_SPEED, PRELOAD, PositionGrip
from motion import errors
from native import TOPICS, control_topic, report
from route import FINGER, JOINTS, LEFT_FINGER, PINCH, REST_ENCODER_BAND
from std_msgs.msg import Float64MultiArray
from tracking import PAUSE_LEAD
from trajectory_profile import FINGER_SPEED

ARCHIVE = "1895ae88078ad293d320aec8dfcb17b4ad708ea02deff627272ab1f064e3df14"
MODES = ("steady", "fast-return", "flow")
# December 15 empty trial in x9-b3-037. J2 at the shelf approach was reduced
# from 0.950 to 0.820 rad. The same waypoint is used for the withdrawal.
PICK = (
    -0.042584961158947256,
    0.030535803896566557,
    -1.4787452054005075,
    0.048,
    -0.36546829691509897,
    -0.3791048246628682,
    -0.6296376439230184,
)
LIFT = (-0.0917668, 0.6972295, -1.5374713, 1.4330131, -0.5227916, -0.1214124, -1.3813889)
APPROACH = (
    0.006874044418687488,
    0.820,
    -0.5409633583745841,
    1.4339192538096752,
    0.25349724487825714,
    0.740398,
    0.18733016317998116,
)
SHELF = (
    0.17612392724759418,
    0.5372206855964754,
    -0.5663090028832284,
    1.1229765328784065,
    -0.029804352914174596,
    0.743398,
    0.1671388529774848,
)
CLOSED, OPEN = 0.002, 0.0257


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def verify_route(config, archive, mode, *, live_xml=None):
    require(
        mode in MODES and hashlib.sha256(Path(archive).read_bytes()).hexdigest() == ARCHIVE,
        "Empty transfer requires the selected take13 archive and rate",
    )
    require((config.open_m, PINCH, config.release_m) == (0.0225, 0.0002, 0.028), "Unexpected gripper profile")
    for q in (PICK, LIFT, APPROACH, SHELF, config.right_park):
        require(
            all(lo <= x <= hi for x, (lo, hi) in zip(q, config.limits[7:14], strict=True)),
            "Transfer waypoint outside the selected joint limits",
        )
    if live_xml is not None:
        root = ElementTree.fromstring(live_xml)
        for side in ("left", "right"):
            hw = root.find(f"ros2_control[@name='openarm_{side}_hardware_interface']/hardware")
            require(
                hw is not None
                and float(hw.findtext("param[@name='gravity_compensation_scale']", "nan")) == 0.6
                and float(hw.findtext("param[@name='gravity_torque_limit_nm']", "nan")) == 2.0,
                f"Unexpected {side} gravity compensation for the empty trial",
            )


def transit(config, start, *, returning, mode):
    require(mode in MODES, "Unknown empty transfer mode")
    route = (APPROACH, LIFT, config.right_park) if returning else (LIFT, APPROACH, SHELF)
    targets = [(*start[:7], *q, start[-1]) for q in route]
    return RightTransit(start, targets, config.limits, returning=returning and mode != "steady", flow=mode == "flow")


class EmptyTransfer(RecordedDrive):
    early_trim = True

    def __init__(self, node, config, planner, stop, pose, *, wire, mode):
        sides = () if mode == "flow" else ("right",)
        super().__init__(node, config, planner, stop, pose, arm_sides=sides)
        self.mode, self.wire = mode, wire
        self.gripper_hold = None
        self.left_guard = StationaryLeft(pose, self.left_finger)
        require(tuple(self.player.arm) == sides and self.player.finger is None, "Unexpected command interfaces")
        pub = node.create_publisher(Float64MultiArray, control_topic(node, TOPICS["gripper"]), 1)
        self.player.finger = CheckedPublisher(pub, stop)
        self.node.empty_cycle = True

    def poll(self):
        q, v = super().poll()
        msg = self.node.last[1]
        self.left_guard.check(self.player.feedback_stamp, q, v, msg.position[msg.name.index(LEFT_FINGER)])
        require(self.interlock.revision == 0, "Revalidate the remaining transfer after an obstacle hold")
        if self.gripper_hold is not None:
            _, width, _, torque = self.wire.current(enabled=True)[FINGER]
            require(
                abs(width - self.gripper_hold) <= 0.0005 and abs(q[-1] - width) <= 0.0002 and abs(torque) < 0.10,
                "Lost the empty gripper hold",
            )
        return q, v

    def reference(self, pose):
        held = self.hold_reference(pose, "right")
        require(
            errors(held, pose)[0] < PAUSE_LEAD
            and all(lo <= x <= hi for x, (lo, hi) in zip(held[:-1], self.config.limits[:-1], strict=True)),
            "Unqualified right hold or reference outside the joint limits",
        )
        return held

    def check_start(self, pose, held):
        from fixed_nuc import verify_hold

        q, v = self.poll()
        require(
            max(map(abs, v[:-1])) <= SPEED_TOL
            and errors(q, pose)[0] <= REST_ENCODER_BAND
            and abs(q[-1] - pose[-1]) <= 0.00025
            and errors(self.reference(q), held)[0] <= REST_ENCODER_BAND,
            "Support changed during the sweep check",
        )
        raw = self.wire.current(enabled=True)
        verify_hold(dict(zip(JOINTS, q)) | {LEFT_FINGER: self.left_finger}, raw)
        return raw[FINGER]

    def play_segment(self, side, start, goal, **kwargs):
        # The previous trim can differ from the encoder start. Keep the JTC preload.
        pose, v = self.poll()
        require(
            side == "right" and stationary(pose, v, start) and abs(pose[-1] - goal[-1]) <= FINGER_TOL,
            "Unexpected motion before the right segment",
        )
        held = self.reference(pose)
        self.validate_arm_path([pose, goal], self.node.stage)
        self.validate_arm_path([held, goal], self.node.stage)
        self.check_start(pose, held)
        self.player.command = held
        super().play_segment(side, held, goal, **kwargs)

    def verify_stream_start(self):
        pose, held, target = self.stream_hold
        _, width, _, torque = self.check_start(pose, held)
        require(abs(width - target) <= 0.0005 and abs(torque) < 0.10, "Empty finger hold changed")

    def follow_profile(self, side, path, goal, *, settle_at=None, grid=False, **kwargs):
        if self.mode != "flow":
            return super().follow_profile(side, path, goal, settle_at=settle_at, grid=grid, **kwargs)
        require(side == "right" and getattr(self, "execution", None) is not None,
                "Flow requires the scoped right-arm MoveIt executor")
        self.execution.execute(self, path, transit=grid)
        self.player.command = goal
        self.endpoint(goal if settle_at is None else settle_at)

    def stream(self, *, returning):
        self.node.stage = "withdraw_return" if returning else "lift_carry_press"
        q, v = self.poll()
        held = self.reference(q)
        finger = OPEN if returning else CLOSED
        start = (*q[:7], *(SHELF if returning else PICK), finger)
        require(stationary(q, v, start) and abs(q[-1] - finger) <= 0.0005, "Unverified transfer start")
        self.stream_hold = q, held, finger
        self.verify_stream_start()
        self.validate_arm_path([q, held], "withdraw_from_shelf" if returning else "lift")
        leg = transit(self.config, held, returning=returning, mode=self.mode)
        total = leg.validate(self, returning=returning)
        if held != tuple(q):
            measured = transit(self.config, q, returning=returning, mode=self.mode)
            total += measured.validate(self, returning=returning)
        self.verify_stream_start()
        goal = tuple(leg.curve(leg.duration))
        phase = "return_wrist" if returning else "press"
        report(
            "continuous_sweep_passed",
            stage=self.node.stage,
            states=total,
            duration_s=leg.duration,
            **({"dispatch": "moveit"} if self.mode == "flow" else {"min_horizon_ms": float(1000 * min(leg.lookahead))}),
            knots=leg.knots.tolist(),
        )
        self.player.command = held
        try:
            self.follow_profile("right", leg, goal, grid=True, period=UPDATE)
        except FixedWaypointLag as lag:
            self.node.stage = phase
            self.correct_endpoint("right", goal, phase, lag)
        self.node.stage = phase
        self.endpoint(goal, finger=True)
        actual, velocity = self.poll()
        require(stationary(actual, velocity, goal) and abs(actual[-1] - finger) <= 0.0005, "Endpoint moved")
        report("empty_transfer_settled", phase=phase, gap_rad=errors(actual, goal)[0], measured=actual)

    def finger_action(self, *, release):
        self.node.stage = phase = "release" if release else "grasp"
        q, v = self.poll()
        target = (*q[:7], *(SHELF if release else PICK), q[-1])
        require(
            stationary(q, v, target) and abs(q[-1] - (CLOSED if release else self.config.open_m)) <= FINGER_TOL,
            "Arm or empty finger is outside the gripper start range",
        )
        held = self.reference(q)
        limit = self.config.release_m if release else PINCH
        relief = OPEN if release else CLOSED
        self.validate(np.linspace(q, (*q[:-1], limit), 40), phase)
        self.check_start(q, held)
        self.gripper_hold = None
        position = q[-1]
        self.player.command = q
        contact = PositionGrip(position)
        started = previous = time.monotonic()
        while time.monotonic() - started < 14.0:
            self.node.pump(0.018)
            actual, speed = self.poll()
            stamp, width, _, tau = self.wire.current(enabled=True)[FINGER]
            require(
                stationary(actual, speed, target) and abs(width - actual[-1]) < 0.0005 and abs(tau) < 0.35,
                "Unexpected motion, CAN discrepancy or empty gripper resistance",
            )
            if not release:
                require(not contact.acquire((stamp, width, tau), position), "Empty closure obstructed")
            now = time.monotonic()
            dt = min(0.05, now - previous)
            previous = now
            if abs(width - relief) <= 0.0002 and abs(actual[-1] - relief) <= 0.00025:
                break
            if release:
                position = max(position, min(limit, width + PRELOAD, position + FINGER_SPEED * dt))
            else:
                position = min(position, max(limit, width - PRELOAD, position - CLOSE_SPEED * dt))
            self.player.finger.publish(Float64MultiArray(data=[position]))
            self.player.command = (*actual[:-1], position)
        else:
            raise RuntimeError("No measured empty gripper endpoint")
        # Relieve pressure in the already checked travel range. Keep the relief
        # rate limited even when the encoder reaches the target before the command.
        Drive.opening(self, relief, phase, checked=True)
        samples = {}
        until = time.monotonic() + 0.7
        while time.monotonic() < until:
            self.node.pump(0.014)
            actual, speed = self.poll()
            stamp, width, _, torque = self.wire.current(enabled=True)[FINGER]
            require(
                stationary(actual, speed, target)
                and abs(width - actual[-1]) <= 0.0002
                and abs(width - relief) <= 0.0005
                and abs(torque) < 0.10,
                "Unverified low-torque empty hold",
            )
            samples[stamp] = abs(torque)
        require(
            len(samples) >= 15 and max(samples) - min(samples) >= 0.50, "Insufficient independent finger feedback"
        )
        self.gripper_hold = relief
        report(
            "empty_gripper_verified",
            phase=phase,
            samples=len(samples),
            width_m=width,
            peak_nm=max(samples.values()),
        )

    def execute_empty(self):
        q, v = self.poll()
        parked = (*q[:7], *self.config.right_park, q[-1])
        after_return = stationary(q, v, parked) and abs(q[-1] - OPEN) <= 0.0005
        require(
            max(map(abs, v[:-1])) <= SPEED_TOL
            and max(map(abs, q[:7])) <= 0.045
            and abs(self.left_finger) <= 0.001
            and (abs(q[-1]) <= 0.001 or after_return)
            and max(abs(a - b) for a, b in zip(q[7:14], self.config.right_park)) <= 0.055,
            "Expected a supported, unloaded near-home start",
        )
        _, width, _, torque = self.check_start(q, self.reference(q))
        require(abs(width - q[-1]) <= 0.0002 and abs(torque) < 0.10, "Gripper loaded at startup")
        report("empty_transfer_start", mode=self.mode, hand_detection=False)
        if not stationary(q, v, parked):
            self.move("right", [self.config.right_park], "home_right")
        self.endpoint(parked, finger=True)
        self.require_park()
        self.opening(self.config.open_m, "open_for_pickup")
        self.move("right", [PICK], "right_approach")
        self.finger_action(release=False)
        self.stream(returning=False)
        self.finger_action(release=True)
        self.stream(returning=True)
        self.require_park()
        report("empty_transfer_complete", mode=self.mode, final_feedback_ns=self.player.feedback_stamp)
