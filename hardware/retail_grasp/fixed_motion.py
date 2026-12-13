"""JTC playback of fixed hardware waypoints with an independent hand-stop lease."""

import argparse
from contextlib import ExitStack, contextmanager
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
from fixed_stop import StopLease
from motion import FINGER_TOL, PERIOD, Player, TrackingLag, errors
from trajectory_profile import FINGER_SPEED
from native import BROADCAST, CLAIMS, TYPE, Native, report
from route import JOINTS, LEFT_FINGER, PINCH, SHELF
from single.planner import dense
from tracking import MAX_LEAD
from trajectory_profile import Profile as Trajectory, arm_window

HERE = Path(__file__).resolve().parent
PARK_TOL = .015
SPEED_TOL = .03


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


class CheckedPublisher:
    def __init__(self, publisher, interlock):
        self.publisher, self.interlock = publisher, interlock

    def publish(self, message):
        revision = getattr(self.interlock, "revision", 0)
        self.interlock.check()
        if revision != getattr(self.interlock, "revision", 0):
            raise LiftHold("Rebuild the command from the measured hold")
        self.publisher.publish(message)


class Interlock:
    def __init__(self, node, profile_digest):
        self.node = node
        self.profile_digest = profile_digest
        self.stop = StopLease()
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

    def receive_heartbeat(self, msg):
        peer = self.peer()
        try:
            packet = json.loads(msg.data)
            session, stamp, stopped = (packet[k] for k in ("session", "stamp_ns", "stop"))
            valid = (isinstance(session, str) and len(session) == 32
                     and packet["profile_sha256"] == self.profile_digest
                     and type(stamp) is int and type(stopped) is bool)
        except (ValueError, KeyError, TypeError):
            valid = False
        if peer is None or not valid:
            self.stop.hold()
            return
        self.stop.receive(stopped, (peer, session), stamp, time.time_ns())

    def check(self):
        self.node.pump(.001)
        if not self.stop.source or self.stop.source[0] != self.peer():
            self.stop.hold()
            raise HandStop("Waiting for the single New NUC perception heartbeat")
        self.stop.check()

class FixedWaypointLag(TrackingLag):
    """The controller finished its span but the measured endpoint did not settle."""


def stationary(q, v, target):
    return errors(q, target)[0] <= PARK_TOL and max(map(abs, v[:-1])) <= SPEED_TOL


class Drive:
    def __init__(self, node, config, planner, interlock, q):
        self.node, self.config, self.planner, self.interlock = node, config, planner, interlock
        self.player = Player(node, q)
        self.player.lease = interlock
        self.player.arm = {side: CheckedPublisher(pub, interlock) for side, pub in self.player.arm.items()}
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
        epoch = self.player.scene_resumes
        while time.monotonic() < stop_at:
            q, v = self.poll()
            if epoch != self.player.scene_resumes:
                raise LiftHold("Recheck the endpoint from the measured hold")
            if stationary(q, v, target) and (not finger or abs(q[-1]-target[-1]) <= FINGER_TOL):
                stamp = self.player.feedback_stamp
                if first is None:
                    first = stamp
                if stamp - first >= 250_000_000:
                    return
            else:
                first = None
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
        points = self.poll()[0], *targets
        self.validate(dense(np.asarray(points), .005), phase, loaded=loaded, placed=self.placed)
        start, goal = points[0], targets[-1]
        q, v = self.poll()
        if not stationary(q, v, start) or abs(q[-1]-start[-1]) > FINGER_TOL:
            raise TrackingLag("Measured state moved while MoveIt was checking the fixed path")
        self.player.command = start
        for start, goal in zip(points[:-1], targets, strict=True):
            self.span(side, start, goal)

    def span(self, side, start, goal, *, settle_at=None):
        # Keep the brake tail within a single checked straight joint span.
        path = Trajectory(start, [goal], stop_at_knots=True)
        epoch = self.player.scene_resumes
        origin = self.node.get_clock().now().nanoseconds
        next_send = 0.
        covered = None
        while True:
            self.node.pump(.015)
            actual, _ = self.poll()
            if epoch != self.player.scene_resumes:
                raise LiftHold("Continue the fixed span from the measured hold")
            elapsed = (self.node.get_clock().now().nanoseconds - origin) * 1e-9
            desired = path.sample(elapsed)[0]
            if errors(actual, desired)[0] > MAX_LEAD:
                raise TrackingLag("Fixed path tracking diverged. Holding last finite trajectory")
            if covered is not None and covered < path.duration and elapsed >= covered:
                raise TrackingLag("Trajectory refresh missed. Holding last finite trajectory")
            if elapsed >= next_send and covered != path.duration:
                window, covered = path.window(elapsed)
                if covered <= elapsed:
                    raise TrackingLag("Next trajectory window expired before publication")
                self.player.arm[side].publish(arm_window(window, origin, side))
                next_send = elapsed + PERIOD
            if elapsed >= path.duration:
                break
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
        self.arm("right", targets, phase, loaded=self.player.grip is not None)

    def run(self):
        self.require_park()
        if self.placed:
            raise RuntimeError("One pouch per run. Clear and recheck the shelf before starting a new run")
        self.left(self.left_name)
        self.opening(self.config.open_m, "open_at_park")
        self.follow_right("approach")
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
    rclpy.init(domain_id=config.control_domain, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with ExitStack() as stack:
            node = Native(False, ros_only=True, control_namespace=config.control_namespace)
            stack.callback(node.destroy_node)
            stop = interlock_factory(node)
            node.wait_direct_ready()
            controller = readback(NUC, config.container, config.control_domain, config.control_namespace)
            xml = verify_controllers(node, controller)
            config.verify_robot(xml)
            node.xml = xml
            _, q, _ = node.state(startup_deadline=time.monotonic()+5, require_pair=True)
            node.existing_hold(q, buses=config.buses)
            node.limits = config.limits
            node.record_tracking(stack.enter_context((folder / "tracking.jsonl").open("x", buffering=1)))
            left_finger = dict(zip(node.last[1].name, node.last[1].position))[LEFT_FINGER]
            request = {**config.request, "active": True, "joints": dict(zip(JOINTS, q)) | {LEFT_FINGER: left_finger}}
            (folder / "request.json").write_text(json.dumps(request, allow_nan=False))
            (folder / "native.urdf").write_text(node.xml)
            (folder / "robot.srdf").write_bytes(config.srdf)
            planner = stack.enter_context(planning(folder, lambda: node.pump(.015), container=True))
            yield node, planner, stop, q
    finally:
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--check", action="store_true", help="Validate the local fixed route and profile")
    args = parser.parse_args()
    config = Profile(args.profile)
    if args.check:
        print(f"Fixed route inputs valid. Checked {sum(map(len, config.right.values()))} right waypoints.")
        return
    config.srdf = (config.workcell / "robot.srdf").read_bytes()
    with live_session(config, lambda node: Interlock(node, config.guard_digest)) as (node, planner, stop, q):
        commands(Drive(node, config, planner, stop, q))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, RuntimeError, ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
        report("fixed_motion_stopped", reason=str(exc) or "operator interrupted")
        sys.exit(1)
