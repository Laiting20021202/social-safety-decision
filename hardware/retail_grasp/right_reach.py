"""Attended, empty right-arm reaches on the New NUC. Ctrl+C ends the test."""

import argparse
from collections import deque
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import select
import shlex
import subprocess
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from active.hand_stop import FRESH_NS, HandStop
from fixed_camera import attach
from fixed_motion import Drive, FixedSpanLag, FixedWaypointLag, PARK_TOL, SPEED_TOL, live_session
from fixed_profile import CAMERAS, CONTROL_NAMESPACE, NUC, Profile, bounds, sha256
from fixed_stop import fresh_pair
from native import report
from route import JOINTS, LEFT_FINGER, joint_limits, supported_arm_command
from single.planner import dense
from trajectory_profile import ARM_SPEED, BRAKE, HORIZON


class ReachPause(HandStop):
    pass


def camera_clock_offset():
    code = "import sys,time\nfor _ in sys.stdin: print(time.time_ns(),flush=True)"
    peer = subprocess.Popen(["ssh", "-T", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3",
                             NUC, "python3 -u -c " + shlex.quote(code)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        samples = []
        for _ in range(7):
            before = time.time_ns()
            peer.stdin.write("clock\n")
            peer.stdin.flush()
            if not select.select([peer.stdout], [], [], 4)[0]:
                raise TimeoutError("No New NUC clock reply")
            remote = int(peer.stdout.readline())
            samples.append((time.time_ns() - before, remote - before))
        best = sorted(samples)[0:3]
        if best[-1][0] > 30_000_000:
            raise ValueError("Camera clock round trip exceeds 30 ms")
        # Each reply minus its request start is an upper bound on the offset.
        return min(upper for _, upper in best) + 2_000_000
    finally:
        peer.stdin.close()
        try:
            peer.wait(timeout=1)
        except subprocess.TimeoutExpired:
            peer.kill()
            peer.wait()
        peer.stdout.close()


class CameraGate:
    """Check each raw exposure. A positive from either eye invalidates all earlier clears."""

    def __init__(self):
        self.lock = threading.RLock()
        self.last = {name: 0 for name in CAMERAS}
        self.clear = deque(maxlen=3)
        self.blocked_at = 0
        self.revision = 0
        self.armed_revision = None
        self.reason = "Waiting for both physical cameras"
        self.failure = None

    def block(self, reason, stamp):
        self.reason = reason
        self.blocked_at = max(self.blocked_at, stamp)
        self.clear.clear()
        self.revision += 1

    def observe(self, name, stamp, hand, now):
        with self.lock:
            if not 0 <= now - stamp < FRESH_NS or stamp <= self.last[name]:
                self.block("Camera timestamp invalid", now)
                return
            if self.last[name] and stamp - self.last[name] >= FRESH_NS:
                self.block("Camera stream interrupted", stamp)
            self.last[name] = stamp
            if hand:
                self.block("Hand in camera view", stamp)
                return
            pair = tuple(self.last.values())
            if (not fresh_pair(pair, now) or min(pair) <= self.blocked_at
                    or self.clear and not all(a > b for a, b in zip(pair, self.clear[-1]))):
                return
            self.clear.append(pair)

    def fresh(self, now):
        return len(self.clear) == 3 and fresh_pair(self.clear[-1], now)

    def check(self):
        with self.lock:
            if self.failure:
                raise RuntimeError(self.failure)
            if not self.fresh(time.time_ns()) or self.armed_revision != self.revision:
                raise ReachPause(self.reason if not self.clear else "Waiting for new clear camera pairs")

    def rearm(self, after, now):
        with self.lock:
            if self.failure:
                raise RuntimeError(self.failure)
            if self.fresh(now) and min(self.clear[0]) > after:
                self.armed_revision = self.revision
                return True
            return False


class CameraHands(CameraGate):
    def __init__(self, stack, config):
        super().__init__()
        import mediapipe as mp
        from grasp_test import HAND_OPTIONS
        self.info = set()
        self.detectors = {eye: stack.enter_context(mp.solutions.hands.Hands(**HAND_OPTIONS)) for eye in CAMERAS}
        expected = config.camera_info

        def matches_info(eye, msg):
            actual = dict(size=[msg.width, msg.height], K=list(msg.k), D=list(msg.d),
                          distortion_model=msg.distortion_model)
            if actual != expected[eye]:
                return False
            self.info.add(eye)
            return True

        config.matches_info = matches_info
        done = threading.Event()

        def sync():
            while not done.is_set():
                try:
                    config.preview_clock_offset_ns = camera_clock_offset()
                except (OSError, ValueError, subprocess.SubprocessError):
                    config.preview_clock_offset_ns = None
                    with self.lock:
                        self.block("Camera clock unavailable", time.time_ns())
                done.wait(15)

        config.preview_clock_offset_ns = None
        thread = threading.Thread(target=sync, daemon=True)
        thread.start()
        stack.callback(thread.join, 4)
        stack.callback(done.set)
        attach(stack, self, config, CAMERAS, republish=False)

    def receive(self, name, msg):
        from hand_watch import crop_hands
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        if name not in self.info:
            return
        now = time.time_ns()
        if not 0 <= now - stamp < FRESH_NS:
            with self.lock:
                self.block("Stale RGB exposure", now)
            return
        image = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (480, 640, 3) or image[::8, ::8].std() < 8:
            with self.lock:
                self.block("Camera image unavailable", now)
            return
        hand = next(crop_hands(self.detectors[name], cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                               crops=False), None) is not None
        self.observe(name, stamp, hand, time.time_ns())


def site(work):
    xml = (work / "native.urdf").read_text()
    request = json.loads((work / "request.json").read_text())
    if (request.get("scene", {}).get("fixture") != "measured-new-nuc-chest-survey"
            or not {"shelf", "support"} <= request.get("fixed_obstacles", {}).keys()):
        raise ValueError("Missing the measured New NUC shelf and support")
    for box in request["fixed_obstacles"].values():
        bounds(box)
    config = SimpleNamespace(container="openarm-dev-lab", control_domain=4, control_namespace=CONTROL_NAMESPACE,
                             buses={"right": "can1", "left": "can2"}, request=request,
                             robot_sha=sha256(work / "native.urdf"), limits=joint_limits(xml),
                             srdf=(work / "robot.srdf").read_bytes(), default_left="held",
                             camera_domain=143, camera_container="openarm-dev-lab-camera-preview",
                             camera_info=json.loads((work / "camera-info.json").read_text()),
                             cameras={eye: dict(node=f"/camera/{eye}", prefix=f"/camera/{eye}",
                                                frame=eye + "_color_optical_frame") for eye in CAMERAS})
    config.previous_right_hold = request.get("previous_right_hold")
    config.verify_robot = partial(Profile.verify_robot, config)
    config.verify_robot(xml)
    return config


class Reach(Drive):
    def check_observer(self, pose):
        fingers = dict(zip(self.node.last[1].name, self.node.last[1].position))
        if (max(abs(a-b) for a, b in zip(pose[:7], self.rest[:7])) > PARK_TOL
                or abs(pose[-1] - self.rest[-1]) > .002
                or abs(fingers[LEFT_FINGER] - self.left_finger) > .002):
            raise RuntimeError("Left arm or a finger moved during the right-arm test")

    def poll(self):
        q, v = super().poll()
        self.check_observer(q)
        return self.geometry(q), v

    def geometry(self, q):
        if not -.002 <= q[-1] <= self.config.limits[-1][1]:
            raise RuntimeError("Unexpected empty gripper reading")
        return (*supported_arm_command(q[:-1], self.config.limits[:-1]), max(0., q[-1]))

    def standstill(self):
        start = time.monotonic()
        steady = None
        anchor = None
        moving_peer = self.node.direct_peer
        while True:
            self.node.pump(.025)
            _, q, v = self.node.state()
            self.check_observer(q)
            now = time.time_ns()
            if (time.monotonic() - start < HORIZON + BRAKE or max(map(abs, v[:-1])) > SPEED_TOL
                    or anchor is None or max(abs(a-b) for a, b in zip(q[:-1], anchor[:-1])) > .004):
                anchor, steady = q, now
            elif now - steady >= 250_000_000 and self.interlock.rearm(steady, now):
                self.node.ready()
                if self.node.direct_peer != moving_peer:
                    raise RuntimeError("Controller owner changed during hold")
                return

    def validate(self, points, phase, *, loaded=False, placed=False):
        # Consume the planner reply even when the camera interrupts a validation.
        # It belongs to this path and cannot be used for a post-stop command.
        stopped = None

        def poll():
            nonlocal stopped
            self.node.pump(.005)
            try:
                self.poll()
            except ReachPause as exc:
                stopped = exc

        samples = np.asarray(list(points)).tolist()
        reply = self.planner.request(dict(op="fixed_validate", q=samples[0], points=samples,
                                          phase=phase, pouch_in_tool=None, placed_pouch=None), poll)
        if stopped:
            raise stopped
        report("fixed_route_checked", phase=phase, samples=reply["checked"])

    def endpoint(self, target, *, finger=False):
        first = None
        end = time.monotonic() + 2.5
        target_tip = self.tip(target)
        while time.monotonic() < end:
            self.node.pump(.02)
            q, v = self.poll()
            observed = self.tip(q)
            reached = np.linalg.norm(observed-target_tip) <= .018
            if self.node.stage == "right_reach_out":
                # The empty-air demo needs a visible displacement. Measure its
                # progress and cross-track error before requesting more torque.
                direction = target_tip - self.park_tip
                length = np.linalg.norm(direction)
                unit = direction / length
                travel = observed - self.park_tip
                along = travel @ unit
                reached = (max(.21, .74*length) <= along <= length+.018
                           and np.linalg.norm(travel - along*unit) <= .028)
            if reached and max(map(abs, v[:-1])) <= SPEED_TOL:
                stamp = self.player.feedback_stamp
                first = stamp if first is None else first
                if stamp - first >= 250_000_000:
                    return
            else:
                first = None
        raise FixedWaypointLag("Right reach endpoint needs a feedback correction")

    def tip(self, q):
        frames = self.model.frames(dict(zip(JOINTS, q)) | {LEFT_FINGER: self.left_finger})
        return np.linalg.solve(frames["openarm_body_link0"], frames["openarm_right_hand_tcp"])[:3, 3]

    def leg(self, target, phase):
        self.node.stage = phase
        speed = 2 * ARM_SPEED
        recoveries = 0
        while True:
            try:
                start, _ = self.poll()
                goal = (*start[:7], *target[7:14], start[-1])
                self.validate(dense(np.asarray([start, goal]), .004), phase)
                reference = getattr(self.node, "previous_right_reference", None)
                command_start = start
                if reference:
                    command_start = (*start[:7], *(reference[n] for n in JOINTS[7:14]), start[-1])
                    self.validate(dense(np.asarray([command_start, goal]), .004), phase)
                q, v = self.poll()
                if max(abs(a-b) for a, b in zip(q, start)) > .008 or max(map(abs, v[:-1])) > SPEED_TOL:
                    raise RuntimeError("Start changed during the MoveIt check")
                self.player.command = command_start
                try:
                    self.node.previous_right_reference = None
                    self.span("right", command_start, goal, arm_speed=speed)
                except FixedWaypointLag as lag:
                    self.correct_waypoint("right", goal, phase, lag)
                q, _ = self.poll()
                return self.tip(q)
            except ReachPause as pause:
                report("right_reach_pause", phase=phase, reason=str(pause))
                self.standstill()
                report("right_reach_clear", phase=phase)
            except FixedSpanLag as lag:
                if recoveries >= 2:
                    raise
                report("right_reach_recheck", phase=phase, reason=str(lag))
                self.standstill()
                recoveries += 1
                speed = min(ARM_SPEED, speed * .5)

    def repeat(self, rest, cycles):
        self.rest = rest
        park = [self.config.request["joints"][name] for name in JOINTS[7:14]]
        home = self.geometry((*rest[:7], *park, rest[-1]))
        target = list(home)
        # Swing forward and outward in front of the surveyed shelf support.
        for index, delta in ((7, .27), (8, .40), (10, .05)):
            target[index] += delta
        if any(not lo <= value <= hi for value, (lo, hi) in zip(target, self.config.limits)):
            raise RuntimeError("Right reach endpoint outside joint limits")
        dx = self.tip(target) - self.tip(home)
        if (not .13 <= dx[0] <= .17 or not -.25 <= dx[1] <= -.20 or not .05 <= dx[2] <= .105
                or not .26 <= np.linalg.norm(dx) <= .31):
            raise RuntimeError("The recorded park does not give the surveyed forward and outward reach")
        direction = np.subtract(target[7:14], park)
        displacement = np.subtract(rest[7:14], park)
        along = np.clip(displacement @ direction / (direction @ direction), 0., 1.)
        if (max(abs(displacement - along * direction)) > .055
                and not getattr(self.node, "previous_right_reference", None)):
            entry = self.config.request.get("right_reach_entry")
            if (not isinstance(entry, list) or len(entry) != 7 or not np.isfinite(entry).all()
                    or max(abs(np.subtract(rest[7:14], entry))) > .024):
                raise RuntimeError("Real right arm is outside the reach corridor or surveyed return pose")
        self.standstill()
        count = 0
        self.park_tip = origin = self.tip(home)
        if np.linalg.norm(self.tip(rest) - origin) > .018:
            self.leg(home, "right_reach_return")
        while cycles is None or count < cycles:
            out = self.leg(target, "right_reach_out")
            delta = out - origin
            if delta[0] < .10 or np.linalg.norm(delta) < .21:
                raise RuntimeError("Measured right TCP did not complete the larger reach")
            report("right_reach_extended", cycle=count+1, delta_xyz_m=delta.tolist(),
                   stroke_m=float(np.linalg.norm(delta)))
            back = self.leg(home, "right_reach_return")
            if np.linalg.norm(back-origin) > .018:
                raise RuntimeError("Measured right TCP did not return within 18 mm")
            count += 1
            report("right_reach_cycle", cycle=count, forward_m=float(delta[0]), stroke_m=float(np.linalg.norm(delta)),
                   return_error_m=float(np.linalg.norm(back-origin)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workcell", type=Path, required=True)
    parser.add_argument("--cycles", type=int, help="Finish after this many measured returns")
    args = parser.parse_args()
    if args.cycles is not None and args.cycles < 1:
        parser.error("--cycles must be positive")
    config = site(args.workcell)
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        gate = CameraHands(stack, config)
        with live_session(config, lambda _: gate) as (node, planner, _, rest):
            drive = Reach(node, config, planner, gate, rest, right_only=True)
            drive.repeat(rest, args.cycles)


if __name__ == "__main__":
    main()
