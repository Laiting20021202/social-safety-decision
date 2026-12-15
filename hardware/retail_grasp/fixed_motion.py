"""JTC playback of fixed hardware waypoints with an independent hand-stop lease."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import rclpy
from rclpy.qos import QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool, Float64MultiArray, String

from active.client import planning
from active.hand_stop import HandStop, LiftHold
from fixed_controller_readback import readback
from fixed_profile import HEARTBEAT_TOPIC, HOSTNAME, NUC, STOP_TOPIC, Profile
from fixed_stop import STOP_AGE_NS, StopLease, fresh_pair
from motion import FINGER_TOL, PERIOD, Player, TrackingLag, errors
from trajectory_profile import ARM_SPEED, BRAKE, FINGER_SPEED, HORIZON
from native import BROADCAST, CLAIMS, TYPE, Native, report
from route import ARM, ENCODER_TICK, FINGER, JOINTS, LEFT_FINGER, PINCH, REST_ENCODER_BAND, SHELF
from single.planner import dense
from tracking import EndpointCorrection, MAX_LEAD, PAUSE_LEAD, TrackingProgress
from trajectory_profile import Profile as Trajectory, arm_window
from wire import checked, decode

HERE = Path(__file__).resolve().parent
PARK_TOL = .015
SPEED_TOL = .03


def motor_names(buses):
    return {buses["right"]: (*ARM["right"], FINGER), buses["left"]: (*ARM["left"], LEFT_FINGER)}


def verify_motor_replies(buses, capture, now):
    """Require advancing enabled replies on the selected arm buses, including both grippers."""
    names = motor_names(buses)
    first, latest = {}, {}
    for line in capture:
        reading = decode(line, buses=names)
        if reading:
            name, sample = reading
            first.setdefault(name, sample[0])
            latest[name] = sample
    missing = [f"{bus}/0x{i:02X} {name}" for bus, joints in names.items()
               for i, name in enumerate(joints, 0x11) if name not in latest or latest[name][0] <= first[name]]
    if missing:
        raise RuntimeError("Missing or non-advancing motor replies: " + ", ".join(missing))
    checked(latest, now, enabled=True)


def motor_preflight(profile, folder):
    # Kernel timestamps and the end of the capture use the same NUC clock.
    remote = f'set -eu\ntest "$(hostname)" = {HOSTNAME}\nreader=candump\n'
    binary = b""
    if source := os.getenv("OPENARM_CANDUMP"):
        binary = Path(source).read_bytes()
        remote += f"""cd "$(mktemp -d /tmp/openarm-receive.XXXXXXXX)"
trap 'rm -f ./candump && rmdir "$PWD"' EXIT
cat > candump
test "$(sha256sum candump | cut -d ' ' -f 1)" = {hashlib.sha256(binary).hexdigest()}
chmod 700 candump
reader=./candump
"""
    remote += 'timeout 2 "$reader" -L -n 320 can1,010:7F0 can2,010:7F0\ndate +%s.%N\n'
    proc = subprocess.run(["ssh", "-T", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", NUC, remote],
                          input=binary, stdout=subprocess.PIPE, timeout=10)
    receipt = folder / "new-nuc-motor-replies.log"
    receipt.write_bytes(proc.stdout)
    lines = proc.stdout.splitlines()
    if proc.returncode or not lines:
        raise RuntimeError(f"Cannot verify motor replies. Check candump on the NUC or OPENARM_CANDUMP. See {receipt}")
    verify_motor_replies(profile.buses, lines[:-1], float(lines[-1]))


def preflight(profile, folder):
    """Observe live CAN traffic and a controller in the New NUC host namespace."""
    code = HERE.parents[1] / ".agents/skills/openarm-can-diagnostics/scripts/can_preflight.py"
    target = shlex.quote(profile.container)
    collector = shlex.join(["python3", "-", "--interfaces", "can1", "can2", "--interval", "1",
                            "--container", profile.container, "--output"])
    remote = f"""set -eu
test "$(hostname)" = {HOSTNAME}
test "$(docker inspect -f '{{{{.HostConfig.NetworkMode}}}}' {target})" = host
docker top {target} -eo pid,comm | awk '$2 == "ros2_control_no" || $2 == "ros2_control_node" {{ n++ }} END {{ exit (n != 1) }}'
folder=$(mktemp -d /tmp/openarm-fixed-can.XXXXXXXX)
status=0
{collector} "$folder/report.json" >&2 || status=$?
cat "$folder/report.json"
exit "$status"
"""
    proc = subprocess.run(["ssh", "-T", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", NUC, remote],
                          input=code.read_bytes(), stdout=subprocess.PIPE, timeout=12)
    receipt = folder / "new-nuc-can.json"
    receipt.write_bytes(proc.stdout)
    if proc.returncode:
        raise RuntimeError(f"New NUC active namespace/controller or CAN preflight failed. See {receipt}")
    evidence = json.loads(proc.stdout)
    def packets(observation, bus, direction):
        link = observation[bus]["link"]
        return (link.get("stats64") or link.get("stats"))[direction]["packets"]

    if not all(packets(evidence["after"], bus, way) > packets(evidence["before"], bus, way)
               for bus in profile.buses.values() for way in ("rx", "tx")):
        raise RuntimeError(f"No advancing CAN request and reply counters on both New NUC interfaces. See {receipt}")
    motor_preflight(profile, folder)


class CheckedPublisher:
    def __init__(self, publisher, interlock):
        self.publisher, self.interlock = publisher, interlock

    def publish(self, message, *, before_send=None):
        revision = getattr(self.interlock, "revision", 0)
        self.interlock.check()
        if revision != getattr(self.interlock, "revision", 0):
            raise LiftHold("Rebuild the command from the measured hold")
        if before_send is not None:
            before_send()
        self.publisher.publish(message)


class TrackingWriter:
    """Keep disk waits outside the empty transfer loop without discarding records."""

    def __init__(self, stream):
        self.stream = stream
        self.pending = deque()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arm-trace")

    def write(self, line):
        while self.pending and self.pending[0].done():
            self.pending.popleft().result()
        if len(self.pending) >= 128:
            raise RuntimeError("Tracking output backlog exceeded 128 records")
        self.pending.append(self.worker.submit(self.stream.write, line))

    def close(self):
        self.worker.shutdown(wait=True)
        for result in self.pending:
            result.result()


class Interlock:
    def __init__(self, node, profile_digest, *, resume_approach=False):
        self.node = node
        self.profile_digest = profile_digest
        self.stop = StopLease()
        self.resume_approach = resume_approach
        self.hand_intrusion = self.resume_fault = False
        self.clear_pair = None
        self.revision = 0
        node.create_subscription(Bool, STOP_TOPIC, self.receive_stop, QoSProfile(depth=20))
        node.create_subscription(String, HEARTBEAT_TOPIC, self.receive_heartbeat, QoSProfile(depth=8))

    def peer(self):
        peers = set()
        for topic in (STOP_TOPIC, HEARTBEAT_TOPIC):
            publishers = self.node.get_publishers_info_by_topic(topic)
            if len(publishers) != 1 or (publishers[0].node_namespace, publishers[0].node_name) != ("/", "cod_grasp_rviz"):
                return None
            peers.add(bytes(publishers[0].endpoint_gid)[:12])
        return peers.pop() if len(peers) == 1 else None

    def receive_stop(self, msg):
        if msg.data:
            self.stop.hold()

    def fail_resume(self):
        self.resume_fault |= self.stop.active
        self.stop.hold()

    def receive_heartbeat(self, msg):
        peer = self.peer()
        now = time.time_ns()
        try:
            packet = json.loads(msg.data)
            session, stamp, stopped = (packet[k] for k in ("session", "stamp_ns", "stop"))
            valid = (isinstance(session, str) and len(session) == 32
                     and packet["profile_sha256"] == self.profile_digest
                     and type(stamp) is int and type(stopped) is bool)
        except (ValueError, KeyError, TypeError):
            valid = False
        if peer is None or not valid:
            self.fail_resume()
            return
        source = (peer, session)
        if self.resume_approach:
            if (not 0 <= now - stamp < STOP_AGE_NS or stamp <= self.stop.stamp
                    or self.stop.source not in (None, source)):
                self.fail_resume()
                return
            condition = packet.get("condition")
            pair = packet.get("clear_pair_ns")
            if stopped and condition in ("hand", "confirming"):
                self.hand_intrusion |= self.stop.active and condition == "hand"
                self.clear_pair = None
            elif not stopped and condition == "clear" and fresh_pair(pair, now):
                self.clear_pair = tuple(pair)
            else:
                self.fail_resume()
                return
        self.stop.receive(stopped, source, stamp, now)

    def check(self):
        self.node.pump(.001)
        if not self.stop.source or self.stop.source[0] != self.peer():
            self.fail_resume()
            raise HandStop("Waiting for the single New NUC perception heartbeat")
        now = time.time_ns()
        if self.resume_approach and (not 0 <= now - self.stop.stamp < STOP_AGE_NS
                                     or (not self.stop.stopped and not fresh_pair(self.clear_pair, now))):
            self.fail_resume()
        self.stop.check(now)

    def wait_for_hand_clear(self, reference):
        """Wait without publishing, then permit only newly checked empty-arm motion."""
        if not self.resume_approach or not self.stop.active or not self.stop.latched:
            raise HandStop("No active, stopped approach to resume")
        source = self.stop.source
        controller = self.node.direct_peer
        before_brake = time.monotonic()
        report("fixed_hand_pause", phase=self.node.stage)
        stable_since, rest_stamp, last_joint = 0, 0, 0
        anchor = None
        prior_pair = (0, 0)
        pairs = last_clear_joint = 0
        while time.monotonic() - before_brake < 30.:
            self.node.pump(.025)
            now = time.time_ns()
            if (self.resume_fault or not source or self.stop.source != source
                    or self.peer() != source[0] or not 0 <= now - self.stop.stamp < STOP_AGE_NS):
                raise HandStop("Perception lease lost while holding the right arm")
            if not self.hand_intrusion and time.monotonic() - before_brake >= STOP_AGE_NS / 1e9:
                raise HandStop("No matching hand intrusion for the stop")
            stamp, pose, velocity = self.node.state()
            if (not 0 <= now - stamp < 250_000_000 or stamp < last_joint
                    or not np.isfinite(pose).all() or not np.isfinite(velocity).all()
                    or max(abs(a - b) for a, b in zip(pose[:7], reference[:7])) > PARK_TOL
                    or abs(pose[-1] - reference[-1]) > FINGER_TOL):
                raise HandStop("Joint feedback, observer hold or finger opening changed during the hand stop")
            last_joint = stamp
            moving = max(map(abs, velocity[:-1])) > SPEED_TOL
            if moving or time.monotonic() - before_brake < HORIZON + BRAKE:
                anchor = None
            if anchor is None or max(abs(a - b) for a, b in zip(pose[:-1], anchor[:-1])) > .005:
                anchor, stable_since = pose, stamp
                rest_stamp, pairs = 0, 0
            if rest_stamp == 0 and stamp - stable_since >= 250_000_000:
                rest_stamp = stamp
            pair = self.clear_pair
            if self.stop.stopped or not fresh_pair(pair, now):
                pairs = 0
                continue
            if (not self.hand_intrusion or not rest_stamp or min(pair) <= rest_stamp or stamp <= last_clear_joint
                    or not all(new > old for new, old in zip(pair, prior_pair))):
                continue
            prior_pair = pair
            last_clear_joint = stamp
            pairs += 1
            if pairs >= 3:
                self.node.ready()
                if self.node.direct_peer != controller:
                    raise HandStop("OpenArm control owner changed during the hand stop")
                self.stop.latched = self.hand_intrusion = False
                self.revision += 1
                report("fixed_hand_clear", phase=self.node.stage, pairs=pairs)
                return
        raise HandStop("Timed out waiting for measured standstill and fresh hand clearance")

class FixedWaypointLag(TrackingLag):
    """The controller finished its span but the measured endpoint did not settle."""


class FixedSpanLag(TrackingLag):
    """The finite trajectory can brake and hold without another command."""


def stationary(q, v, target):
    return errors(q, target)[0] <= PARK_TOL and max(map(abs, v[:-1])) <= SPEED_TOL


def straight_waypoints(start, targets):
    """Remove stationary stops only along the exact same directed joint-space line."""
    kept = [np.asarray(start, float)]
    for raw in targets:
        end = np.asarray(raw, float)
        while len(kept) > 1:
            first, middle = kept[-2:]
            chord = end - first
            norm = chord @ chord
            fraction = (middle - first) @ chord / norm if norm > 1e-20 else -1.
            if not 0. < fraction < 1. or np.max(abs(middle - first - fraction * chord)) > 1e-9:
                break
            kept.pop()
        kept.append(end)
    return [tuple(q) for q in kept[1:]]


class Drive:
    resume_approach = False
    early_trim = False
    at_endpoint = staticmethod(stationary)

    def __init__(self, node, config, planner, interlock, q, *, right_only=False, arm_sides=("left", "right")):
        self.node, self.config, self.planner, self.interlock = node, config, planner, interlock
        sides = ("right",) if right_only else arm_sides
        self.player = Player(node, q, arm_sides=sides, command_gripper=len(sides) == 2)
        self.player.lease = interlock
        self.player.arm = {side: CheckedPublisher(pub, interlock) for side, pub in self.player.arm.items()}
        if self.player.finger is not None:
            self.player.finger = CheckedPublisher(self.player.finger, interlock)
        self.placed = False
        self.left_name = config.default_left
        from kinematics import Model
        self.model = Model(node.xml)
        msg = node.last[1]
        self.left_finger = dict(zip(msg.name, msg.position))[LEFT_FINGER]
        from grasp_test import HELD_TOPIC, LATCHED
        from visualization_msgs.msg import MarkerArray
        self.held = node.create_publisher(MarkerArray, HELD_TOPIC, LATCHED)

    def poll(self):
        return self.player.monitor()

    def validate(self, points, phase, *, loaded=False, placed=False):
        samples = np.asarray(list(points), dtype=float).tolist()
        checked = self.planner.request(
            dict(op="fixed_validate", q=samples[0], phase=phase, points=samples,
                 pouch_in_tool=self.config.pouch_in_tool if loaded else None,
                 placed_pouch=self.config.placed_pouch if placed else None),
            lambda: (self.poll(), False)[1])
        report("fixed_route_checked", phase=phase, samples=checked["checked"])

    def require_park(self):
        q, v = self.poll()
        park = (*q[:7], *self.config.right_park, q[-1])
        if not stationary(q, v, park):
            raise TrackingLag("Right arm must be stationary at the recorded park pose")

    def endpoint(self, target, *, finger=False):
        stop_at = time.monotonic() + 3.
        first = None
        stable = previous = anchor = None
        epoch = self.player.scene_resumes
        while time.monotonic() < stop_at:
            q, v = self.poll()
            if epoch != self.player.scene_resumes:
                raise LiftHold("Recheck the endpoint from the measured hold")
            if self.at_endpoint(q, v, target) and (not finger or abs(q[-1]-target[-1]) <= FINGER_TOL):
                stamp = self.player.feedback_stamp
                if first is None:
                    first = stamp
                if stamp - first >= 250_000_000:
                    return
                stable = None
            else:
                first = None
                # An empty right-arm endpoint can be motionless outside tolerance.
                # Hand it to the existing checked trim, never count it as reached.
                if (self.early_trim and not finger and max(map(abs, v[:-1])) <= SPEED_TOL
                        and PARK_TOL < errors(q, target)[0] < PAUSE_LEAD
                        and abs(q[-1]-target[-1]) <= FINGER_TOL):
                    stamp = self.player.feedback_stamp
                    if (stable is None or not 0 <= stamp - previous <= 80_000_000
                            or errors(q, anchor)[0] > 2 * ENCODER_TICK):
                        stable, anchor = stamp, tuple(q)
                    previous = stamp
                    if stamp - stable >= 500_000_000:
                        break
                else:
                    stable = None
            self.node.pump(.022)
        q, v = self.poll()
        if epoch != self.player.scene_resumes:
            raise LiftHold("Recheck the endpoint from the measured hold")
        axis = max(range(14), key=lambda i: abs(q[i] - target[i]))
        detail = (f"{JOINTS[axis]} measured {q[axis]:.5f} rad, target {target[axis]:.5f} rad, "
                  f"error {target[axis] - q[axis]:+.5f} rad, max speed {max(map(abs, v[:-1])):.3f} rad/s")
        if finger:
            detail += f", gripper {q[-1]:.5f} m vs {target[-1]:.5f} m"
        raise FixedWaypointLag("Fixed waypoint was not reached and held in measured feedback. " + detail)

    def arm(self, side, targets, phase, *, loaded=False):
        self.node.stage = phase
        pausable = self.resume_approach and side == "right" and phase == "approach" and not loaded
        remaining, resumed = 0, False
        reference = self.poll()[0]
        while remaining < len(targets):
            try:
                start = self.poll()[0]
                goals = targets[remaining:]
                if phase.startswith("left_") or phase in ("home_right", "home_left", "transfer", "withdraw"):
                    goals = straight_waypoints(start, goals)
                # Keep indices in the reduced, newly checked route.
                targets = [*targets[:remaining], *goals]
                if resumed:
                    goals = [(*start[:7], *goal[7:14], start[-1]) for goal in goals]
                points = (start, *goals)
                self.validate(dense(np.asarray(points), .005), phase, loaded=loaded, placed=self.placed)
                q, v = self.poll()
                if not stationary(q, v, start) or abs(q[-1]-start[-1]) > FINGER_TOL:
                    raise TrackingLag("Measured state moved while MoveIt was checking the fixed path")
                self.player.command = start
                for start, goal in zip(points[:-1], goals, strict=True):
                    try:
                        self.span(side, start, goal)
                    except FixedWaypointLag as lag:
                        if loaded or not (phase.startswith("left_") or phase in ("home_right", "approach", "withdraw")):
                            raise
                        self.correct_waypoint(side, goal, phase, lag)
                        remaining += 1
                        break
                    remaining += 1
            except HandStop:
                if not pausable or self.player.grip is not None:
                    raise
                self.interlock.wait_for_hand_clear(reference)
                self.player.scene_resumes = self.interlock.revision
                resumed = True
        return resumed

    def correct_waypoint(self, side, goal, phase, lag):
        """Apply a checked endpoint correction to the moving, empty arm."""
        side_axes = range(7) if side == "left" else range(7, 14)
        prior = [0.] * 14
        trim = EndpointCorrection()
        for _ in range(2):
            pose, velocity = self.poll()
            if (max(map(abs, velocity[:-1])) > SPEED_TOL or abs(pose[-1] - goal[-1]) > FINGER_TOL
                    or any(abs(a - b) > PARK_TOL for i, (a, b) in enumerate(zip(pose[:-1], goal[:-1]))
                           if i not in side_axes)):
                raise lag
            bias = trim.step(goal, pose, prior, self.config.limits, tolerance=PARK_TOL)
            offset = [float(np.clip(bias[i], -.04, .04)) if i in side_axes else 0. for i in range(14)]
            if offset == prior:
                raise lag
            corrected = (*[goal[i] + offset[i] if i in side_axes else pose[i] for i in range(14)], pose[-1])
            epoch = self.player.scene_resumes
            self.validate(dense(np.asarray([pose, corrected]), .005), phase, placed=self.placed)
            current, velocity = self.poll()
            if (epoch != self.player.scene_resumes
                    or errors(current, pose)[0] > REST_ENCODER_BAND
                    or abs(current[-1] - pose[-1]) > FINGER_TOL
                    or max(map(abs, velocity[:-1])) > SPEED_TOL):
                raise lag
            report("fixed_endpoint_correction", phase=phase, offsets_rad=offset)
            self.player.command = pose
            prior = offset
            try:
                self.span(side, pose, corrected, settle_at=goal)
                return
            except FixedWaypointLag as error:
                lag = error
        raise lag

    def span(self, side, start, goal, *, settle_at=None, arm_speed=ARM_SPEED):
        # Keep the brake tail within a single checked straight joint span.
        path = Trajectory(start, [goal], arm_speed=arm_speed, stop_at_knots=True)
        self.follow_profile(side, path, goal, settle_at=settle_at)

    def follow_profile(self, side, path, goal, *, settle_at=None, period=PERIOD, grid=False):
        epoch = self.player.scene_resumes
        publisher = self.player.arm[side]
        stream = None
        if grid:
            from fixed_stream import PreparedStream, UPDATE
            if period != UPDATE or side != "right":
                raise ValueError("Expected the checked 20 ms right-arm stream")
            stream = PreparedStream(self, path)
        origin = self.node.get_clock().now().nanoseconds
        next_send = 0.
        covered = None
        response = TrackingProgress(following_shoulder=(
            grid and getattr(self.node, "empty_cycle", False) is True
        ))
        while True:
            if stream:
                stream.begin_poll()
            self.node.pump(min(.015, period / 4))
            if stream:
                stream.end_pump()
            actual, _ = self.poll()
            if stream:
                stream.end_poll()
            if epoch != self.player.scene_resumes:
                raise LiftHold("Continue the fixed span from the measured hold")
            elapsed_ns = self.node.get_clock().now().nanoseconds - origin
            elapsed = elapsed_ns * 1e-9
            desired = path.sample(elapsed)[0]
            error = errors(actual, desired)[0]
            if (error > MAX_LEAD or covered is not None
                    and response.lagging(time.monotonic(), actual[:-1], desired[:-1])):
                axis = int(np.argmax(abs(np.asarray(desired[:-1]) - actual[:-1])))
                report("fixed_tracking_pause", phase=self.node.stage, joint=JOINTS[axis],
                       measured_rad=actual[axis], desired_rad=float(desired[axis]),
                       error_rad=error, feedback_stamp_ns=self.player.feedback_stamp)
                raise FixedSpanLag(f"Fixed path tracking lag at {JOINTS[axis]}: {error:.5f} rad. "
                                   "Holding the last finite trajectory for measured revalidation")
            if stream:
                covered = stream.update(origin, elapsed_ns, publisher)
            elif covered is not None and covered < path.duration and elapsed >= covered:
                raise FixedSpanLag("Trajectory refresh missed. Holding last finite trajectory")
            elif elapsed >= next_send and covered != path.duration:
                window, covered = path.window(elapsed)
                if covered <= elapsed:
                    raise FixedSpanLag("Next trajectory window expired before publication")
                publisher.publish(arm_window(window, origin, side))
                next_send = elapsed + period
            if elapsed >= path.duration:
                break
        if stream:
            stream.report()
        self.player.command = goal
        self.endpoint(goal if settle_at is None else settle_at)

    def opening(self, opening, phase, *, checked=False):
        self.node.stage = phase
        q = self.poll()[0]
        target = (*q[:-1], opening)
        if not checked:
            self.validate(np.linspace(q, target, 45), phase, placed=self.placed)
        width = self.player.command[-1]
        epoch = self.player.scene_resumes
        tick = time.monotonic()
        while width != opening:
            self.node.pump(.025)
            self.poll()
            if epoch != self.player.scene_resumes:
                raise LiftHold("Continue opening from the measured hold")
            now = time.monotonic()
            step = FINGER_SPEED * min(now-tick, .05)
            tick = now
            width = float(np.clip(opening, width-step, width+step))
            self.player.finger.publish(Float64MultiArray(data=[width]))
            self.player.command = (*q[:-1], width)
        self.endpoint(target, finger=True)

    def mark_grip(self, q=None):
        from grasp_test import held_markers

        pose = np.asarray(self.config.pouch_in_tool)
        if q is not None:
            links = self.model.frames(dict(zip(JOINTS, q)) | {LEFT_FINGER: self.left_finger})
            pose = np.linalg.solve(links["openarm_body_link0"], links[SHELF["tip_link"]]) @ pose
        markers = held_markers(pose, released=q is not None)
        stamp = self.node.get_clock().now().to_msg()
        for marker in markers.markers:
            marker.header.stamp = stamp
        self.held.publish(markers)

    def left(self, name):
        self.require_park()
        q = self.poll()[0]
        target = (*self.config.left[name], *q[7:])
        if errors(q, target)[0] > PARK_TOL:
            self.arm("left", [target], "left_" + name)
        else:
            self.endpoint(target)
        self.left_name = name
        report("left_observation_ready", name=name)

    def home(self):
        if self.placed or self.player.grip is not None:
            raise RuntimeError("Clear the workcell and start a new session before homing")
        q, _ = self.poll()
        park = (*q[:7], *self.config.right_park, q[-1])
        if errors(q, park)[0] > PARK_TOL:
            self.arm("right", [park], "home_right")
        selected = self.left_name
        self.left(self.config.home_left)
        self.left_name = selected
        self.endpoint((*self.config.left[self.config.home_left], *park[7:]), finger=True)
        self.validate([self.poll()[0]], "home_hold")
        report("fixed_home_ready", left_pose=self.config.home_left)

    def follow_right(self, phase):
        q = self.poll()[0]
        targets = [(*q[:7], *right, q[-1]) for right in self.config.right[phase]]
        return self.arm("right", targets, phase, loaded=self.player.grip is not None)

    def run(self):
        self.require_park()
        if self.placed:
            raise RuntimeError("One pouch per run. Clear and recheck the shelf before starting a new run")
        self.left(self.left_name)
        self.opening(self.config.open_m, "open_at_park")
        if self.follow_right("approach"):
            raise HandStop("Empty approach resumed and reached its endpoint. Recheck pouch alignment before gripping")
        at_pickup = self.poll()[0]
        self.validate(np.linspace(at_pickup, (*at_pickup[:-1], PINCH), 24), "close_at_pickup")
        self.node.stage = "grasp"
        self.player.packet = 1
        self.player.close_at_pickup("package")
        self.mark_grip()
        for phase in ("lift", "transfer", "seat"):
            self.follow_right(phase)
        self.node.stage = "release"
        q = self.poll()[0]
        # Check opening and withdrawal before releasing. The carried-pouch
        # envelope is included until opening, then the measured slot is occupied.
        opening = (*q[:-1], self.config.open_m)
        self.validate(np.linspace(q, opening, 45), "release", loaded=True)
        withdrawal = [opening, *((*q[:7], *right, opening[-1]) for right in self.config.right["withdraw"])]
        self.validate(dense(np.asarray(withdrawal), .005), "withdraw", placed=True)
        measured, velocity = self.poll()
        if not stationary(measured, velocity, q) or abs(measured[-1]-q[-1]) > FINGER_TOL:
            raise TrackingLag("The seated pose moved during release validation")
        self.player.grip = None
        self.opening(opening[-1], "release", checked=True)
        self.placed = True
        self.mark_grip(q)
        self.follow_right("withdraw")
        report("fixed_place_complete", left_held=self.left_name)


def verify_controllers(node, observed):
    if node.direct_peer.hex() != observed["peer"]:
        raise RuntimeError("New NUC SSH joint-state publisher differs from the workstation DDS peer")
    live = {ctrl["name"]: ctrl for ctrl in observed["controllers"]}
    for name in (*CLAIMS, BROADCAST):
        ctrl = live.get(name)
        if (ctrl is None or ctrl["state"] != "active" or ctrl["type"] != TYPE[name]
                or set(ctrl["claimed_interfaces"]) != CLAIMS.get(name, set())):
            raise RuntimeError(f"New NUC {name} is not active with the required native interfaces")
    xml = observed["robot_description"]
    if node.xml is not None and node.xml != xml:
        raise RuntimeError("New NUC robot descriptions differ between SSH and DDS")
    return xml


def commands(drive):
    print("Commands: HOME, LEFT <name>, RUN, QUIT. Ctrl+C stops motion.", flush=True)
    print("Left poses: " + ", ".join(drive.config.left), flush=True)
    while True:
        # Service feedback and the perception lease while waiting for the operator.
        drive.node.pump(.05)
        if not select.select([sys.stdin], [], [], 0)[0]:
            continue
        line = sys.stdin.readline()
        if not line or line.strip().upper() == "QUIT":
            return
        tokens = line.strip().split()
        if tokens and tokens[0].upper() == "LEFT" and len(tokens) == 2 and tokens[1] in drive.config.left:
            action = lambda: drive.left(tokens[1])
        elif line.strip().upper() == "HOME":
            action = drive.home
        elif [token.upper() for token in tokens] == ["RUN"]:
            action = drive.run
        else:
            print("Use HOME, LEFT <known pose>, RUN or QUIT", flush=True)
            continue
        try:
            drive.interlock.check()
        except HandStop as exc:
            print(str(exc), flush=True)
            continue
        drive.interlock.hand_intrusion = drive.interlock.resume_fault = False
        drive.interlock.stop.active = True
        try:
            action()
        finally:
            drive.interlock.stop.active = False


@contextmanager
def live_session(config, interlock_factory):
    if not sys.stdin.isatty():
        raise RuntimeError("The physical session requires an attended terminal")
    if os.getenv("OPENARM_GRASP_IO") == "isaac" or os.getenv("ROS_LOCALHOST_ONLY") == "1":
        raise RuntimeError("Select the New NUC ROS graph before opening the physical driver")
    folder = Path(tempfile.mkdtemp(prefix="openarm-fixed-", dir=Path.home() / ".local/state"))
    print(f"New NUC run evidence at {folder}", flush=True)
    preflight(config, folder)
    with controller_session(config, interlock_factory, folder) as session:
        yield session


@contextmanager
def controller_session(config, interlock_factory, folder, *, operator=None):
    on_nuc = operator is not None
    if on_nuc:
        from fixed_controller_readback import inspect
        operator()
        controller = inspect(config.control_namespace)
    rclpy.init(domain_id=config.control_domain, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with ExitStack() as stack:
            node = Native(False, check_driver=operator, ros_only=True, control_namespace=config.control_namespace)
            stack.callback(node.destroy_node)
            stop = interlock_factory(node)
            node.wait_direct_ready()
            if not on_nuc:
                controller = readback(NUC, config.container, config.control_domain, config.control_namespace)
            xml = verify_controllers(node, controller)
            config.verify_robot(xml)
            node.xml = xml
            _, q, _ = node.state(startup_deadline=time.monotonic()+5, require_pair=True)
            node.existing_hold(q, buses=config.buses, previous_right_hold=getattr(config, "previous_right_hold", None))
            node.limits = config.limits
            trace = stack.enter_context((folder / "tracking.jsonl").open("x", buffering=1))
            flow = on_nuc and getattr(config, "empty_stream", None) == "flow"
            if flow:
                trace = TrackingWriter(trace)
                stack.callback(trace.close)
            node.record_tracking(trace)
            left_finger = dict(zip(node.last[1].name, node.last[1].position))[LEFT_FINGER]
            request = {**config.request, "active": True, "joints": dict(zip(JOINTS, q)) | {LEFT_FINGER: left_finger}}
            (folder / "request.json").write_text(json.dumps(request, allow_nan=False))
            (folder / "native.urdf").write_text(node.xml)
            (folder / "robot.srdf").write_bytes(config.srdf)
            planner = stack.enter_context(planning(folder, lambda: node.pump(.015), container=not on_nuc, flow=flow))
            if on_nuc:
                operator()
            yield node, planner, stop, q
    finally:
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--check", action="store_true", help="Validate the local fixed route and profile")
    parser.add_argument("--resume-approach", action="store_true",
                        help="Allow the empty approach to resume after verified standstill and fresh hand clearance")
    args = parser.parse_args()
    config = Profile(args.profile)
    if args.check:
        print(f"Fixed route inputs valid. Checked {sum(map(len, config.right.values()))} right waypoints.")
        return
    config.srdf = (config.workcell / "robot.srdf").read_bytes()
    with live_session(config, lambda node: Interlock(node, config.guard_digest,
                                                      resume_approach=args.resume_approach)) as (node, planner, stop, q):
        drive = Drive(node, config, planner, stop, q)
        drive.resume_approach = args.resume_approach
        commands(drive)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        report("fixed_motion_stopped", reason=str(exc) or "operator interrupted")
        sys.exit(1)
