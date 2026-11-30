"""Replay synchronized smooth curves on the native JTCs with bounded stopping distance."""
import os
import select
import time
from pathlib import Path

from builtin_interfaces.msg import Duration, Time
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from native import TOPICS, report
from trajectory_profile import Profile
from route import ARM, CONTROLLER, GRIPPER, SIDES

PERIOD = .10          # seconds between overlapping arm messages
ARM_SPEED = .045      # peak rad/s
FINGER_SPEED = .008   # peak single-finger m/s
ARM_TOL = .030
MAX_LEAD = .105
FINGER_TOL = .0017


class TrackingLag(RuntimeError):
    """Feedback is available but the reference or endpoint was not tracked."""


def errors(actual, target):
    return max(abs(a-b) for a, b in zip(actual[:-1], target[:-1])), abs(actual[-1]-target[-1])


class Heartbeat:
    def __init__(self, mock):
        self.mock = mock
        self.input = b""
        self.lamp = None
        self.last = time.monotonic()

    def check(self):
        if self.mock:
            return
        if select.select([0], [], [], 0)[0]:
            chunk = os.read(0, 4096)
            if not chunk:
                raise RuntimeError('operator connection closed; stopping at last short target')
            self.input += chunk
            while b'\n' in self.input:
                key, self.input = self.input.split(b'\n', 1)
                if key in (b'GREEN', b'RED'):
                    self.lamp = key
            self.last = time.monotonic()
        if time.monotonic() - self.last > 1.8:
            raise RuntimeError('operator heartbeat lost; stopping at last short target')


class Player:
    def __init__(self, node, rest):
        self.node = node
        self.command = rest
        self.nominal = rest
        self.finger_command = None
        self.trim = [0.] * len(rest)
        self.lease = Heartbeat(node.mock)
        self.arm = {s: node.create_publisher(JointTrajectory, TOPICS[s], 1) for s in SIDES}
        self.finger = node.create_publisher(Float64MultiArray, TOPICS['gripper'], 1)
        self.next_check = 0.
        self.last_stamp = 0
        self.last_stamp_change = time.monotonic()

    def monitor(self):
        self.lease.check()
        now = time.monotonic()
        if now >= self.next_check:
            self.node.ready(True)
            self.node.bus.sample(SIDES)
            self.next_check = now + .65
        stamp, actual, velocity = self.node.state()
        if stamp > self.last_stamp:
            self.last_stamp_change = now
            self.last_stamp = stamp
        if now - self.last_stamp_change > .24:
            raise RuntimeError('encoder sequence stopped')
        a, g = errors(actual, self.command)
        if a > MAX_LEAD + .020 or g > .007:
            raise RuntimeError(f'tracking fault: arm={a:.4f}rad finger={g:.4f}m')
        return actual, velocity

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.node.pump(min(.04, end-time.monotonic()))
            self.monitor()

    def send_window(self, path, elapsed, origin_ns):
        points, end = path.window(elapsed)
        sec, ns = divmod(origin_ns, 10**9)
        for side, offset in [('left', 0), ('right', 7)]:
            msg = JointTrajectory(joint_names=list(ARM[side]))
            msg.header.stamp = Time(sec=sec, nanosec=ns)
            for t, q, v, a in points:
                sec_t, ns_t = divmod(round(t*1e9), 10**9)
                part = slice(offset, offset+7)
                msg.points.append(JointTrajectoryPoint(
                    positions=q[part].tolist(), velocities=v[part].tolist(), accelerations=a[part].tolist(),
                    time_from_start=Duration(sec=sec_t, nanosec=ns_t)))
            self.arm[side].publish(msg)
        return end

    def trimmed(self, target):
        return tuple(min(hi, max(lo, q + correction))
                     for q, correction, (lo, hi) in zip(target, self.trim, self.node.limits))

    def follow(self, targets, speed, finger_speed, history=None):
        path = Profile(self.command, [self.trimmed(q) for q in targets], speed, finger_speed)
        origin = self.node.get_clock().now().nanoseconds
        next_send = 0.
        covered = None
        smallest_overlap = None
        passed = 0
        while True:
            elapsed = (self.node.get_clock().now().nanoseconds - origin)*1e-9
            if elapsed < 0.:
                raise RuntimeError('ROS clock moved backward')
            t = min(elapsed, path.duration)
            reference = tuple(path.sample(t)[0])
            self.monitor()
            if elapsed >= next_send and t < path.duration:
                if covered is not None and covered < path.duration:
                    overlap = covered - elapsed
                    if overlap <= 0.:
                        raise RuntimeError('command stream interrupted; remaining buffered motion will stop')
                    smallest_overlap = overlap if smallest_overlap is None else min(smallest_overlap, overlap)
                covered = self.send_window(path, t, origin)
                next_send = elapsed + PERIOD
            if self.finger_command is None or abs(reference[-1] - self.finger_command) > .000008:
                self.finger.publish(Float64MultiArray(data=[reference[-1]]))
                self.finger_command = reference[-1]
            self.command = reference
            while passed < len(targets) and t >= path.knots[passed+1]:
                self.nominal = targets[passed]
                if history is not None:
                    history.append(self.nominal)
                passed += 1
            if t >= path.duration:
                break
            self.node.pump(.018)
        return smallest_overlap

    def settled(self, target, dwell=.65):
        deadline = time.monotonic() + 9.
        next_trim = time.monotonic() + .65
        since = None
        first = None
        while time.monotonic() < deadline:
            actual, velocity = self.monitor()
            arm, finger = errors(actual, target)
            slow = max(map(abs, velocity[:-1])) <= .075
            if slow and arm <= ARM_TOL and finger <= FINGER_TOL:
                if first is None or errors(actual, first)[0] > .009 or errors(actual, first)[1] > .00065:
                    since, first = time.monotonic(), actual
                if time.monotonic() - since >= dwell:
                    return actual
            else:
                since = first = None
                if slow and arm > ARM_TOL and time.monotonic() >= next_trim:
                    before = self.trimmed(target)
                    for i, (wanted, measured) in enumerate(zip(target[:-1], actual)):
                        error = wanted - measured
                        if abs(error) > .020:
                            addition = max(-.024, min(.024, error*.70))
                            self.trim[i] = max(-.055, min(.055, self.trim[i]+addition))
                    if errors(before, self.trimmed(target))[0] > .0005:
                        self.follow([target], .018, .004)
                    next_trim = time.monotonic() + .7
            self.node.pump(.025)
        raise TrackingLag(f'endpoint did not settle: arm={arm:.4f}rad finger={finger:.4f}m')



def release_at_rest(node, rest):
    node.ready(True)
    _, current, velocity = node.state()
    if errors(current, rest)[0] > .055 or max(map(abs, velocity[:-1])) > .10:
        raise RuntimeError('drive release requires the stationary recorded support pose')
    actual = node.power_down_at_rest()
    a, _ = errors(actual, rest)
    if a > .06:
        raise RuntimeError(f'arms settled away from the original supported rest ({a:.4f}rad)')
    if not node.mock:
        Path(__file__).with_name("released-at-rest").touch(exist_ok=False)
    return actual, a


def execute(node, rest, stages):
    # The operator confirms this stationary hanging position. Elbow/shoulder bounds
    # prevent a raised pose or a prior hold from being saved as natural rest.
    for offset in (0, 7):
        if any(abs(rest[offset+i]) > bound for i, bound in ((0, .20), (1, .20), (3, .28))):
            raise RuntimeError('start with both arms supported in natural rest')
    player = Player(node, rest)
    node.pump(.5)
    for key, controller in (*CONTROLLER.items(), ('gripper', GRIPPER)):
        subscribers = node.get_subscriptions_info_by_topic(TOPICS[key])
        if not any((s.node_name, s.node_namespace) == (controller, '/') for s in subscribers):
            raise RuntimeError('command subscriber missing: ' + controller)
    node.ready()
    history = [rest]
    motion_started = False
    try:
        player.lease.check()
        node.evidence('holding measured positions in native controllers', SIDES)
        node.ready(True)
        player.next_check = time.monotonic() + .5
        # Let the gravity compensation ramp at the original measured hold.
        player.wait(1.55)
        if not node.mock and os.environ.get('OPENARM_VERIFY_LED') == '1':
            player.lease.lamp = None
            report('awaiting_lamp', expected='GREEN', drive_status='16 enabled, holding measured rest')
            until = time.monotonic() + 120.
            while player.lease.lamp is None and time.monotonic() < until:
                player.wait(.1)
            if player.lease.lamp != b'GREEN':
                player.settled(rest)
                release_at_rest(node, rest)
                raise RuntimeError('operator lamp confirmation absent or red; released at support')
            report('operator_observed_green')
        motion_started = True
        for stage in stages:
            report('stage', name=stage.name)
            speed, finger_speed = (.12, .014) if node.mock else (ARM_SPEED, FINGER_SPEED)
            overlap = player.follow(stage.targets, speed, finger_speed, history)
            dwell = {'left_alternate_view': 1.35, 'empty_pinch': 1.20, 'reopen': .85}.get(stage.name, .65)
            actual = player.settled(stage.targets[-1], dwell=dwell)
            report('reached', name=stage.name, positions=actual, errors=errors(actual, stage.targets[-1]),
                   stationary_seconds=dwell, min_reference_overlap_s=overlap)
        actual, a = release_at_rest(node, rest)
        report('cycle_complete', empty_pinches=1, max_rest_error_rad=a, positions=actual)
    except TrackingLag as cause:
        # Reverse only this run's already traversed waypoints while feedback,
        # exclusive ownership and the operator heartbeat are still healthy.
        node.ready(True)
        node.evidence('tracking stop before return', SIDES)
        player.lease.check()
        _, actual, _ = node.state()
        if max(abs(a-b) for a, b in zip(player.command[:-1], actual[:-1])) >= MAX_LEAD + .015:
            raise RuntimeError('tracking stop outside controlled-return envelope; support retained') from cause
        report('return_after_tracking_stop', reason=str(cause), measured=actual, command=player.command)
        if len(history) > 1 and max(errors(player.nominal, history[-1])) < 1e-8:
            history.pop()  # The last commanded endpoint itself failed to settle.
        player.nominal = player.command = actual
        player.trim = [0.] * len(rest)
        player.next_check = time.monotonic() + .5
        for knot in reversed(history):
            player.follow([(*knot[:-1], actual[-1])], .038, .006)
        player.settled((*rest[:-1], actual[-1]))
        returned, err = release_at_rest(node, rest)
        report('trial_incomplete_at_rest', positions=returned, max_rest_error_rad=err)
        raise
    except BaseException:
        if not motion_started and not node.mock and not Path(__file__).with_name("released-at-rest").exists():
            try:
                release_at_rest(node, rest)
            except RuntimeError as release_error:
                report('release_unconfirmed', reason=str(release_error))
        report('interrupted', last_command=player.command,
               handover='Short segments stopped. Check live drive state and support before releasing.')
        raise
