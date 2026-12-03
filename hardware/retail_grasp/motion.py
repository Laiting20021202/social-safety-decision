"""Replay synchronized smooth curves on the native JTCs with bounded stopping distance."""
import os
import select
import time
from pathlib import Path

from builtin_interfaces.msg import Duration, Time
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from native import TOPICS, report
from route import REST_ENCODER_BAND, REST_LIMIT_MARGIN, supported_arm_command
from trajectory_profile import Profile, ARM_SPEED, FINGER_SPEED
from grip import Grip, PRELOAD
from route import PINCH
from route import ARM, CONTROLLER, GRIPPER, SIDES

PERIOD = .10          # seconds between overlapping arm messages
ARM_TOL = .030
MAX_LEAD = .105
FINGER_TOL = .0017


class TrackingLag(RuntimeError):
    """Feedback is available but the reference or endpoint was not tracked."""


def errors(actual, target):
    return max(abs(a-b) for a, b in zip(actual[:-1], target[:-1])), abs(actual[-1]-target[-1])


class OperatorStop(RuntimeError):
    """The operator requested a hold before the supported release."""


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
                if key == b'STOP':
                    raise OperatorStop('stop-all 已取消後續指令。')
                if key in (b'GREEN', b'RED'):
                    self.lamp = key
            self.last = time.monotonic()
        if time.monotonic() - self.last > 1.8:
            raise RuntimeError('operator heartbeat lost; stopping at last short target')


class Player:
    def __init__(self, node, rest):
        self.node = node
        self.command = rest
        self.grip = None
        self.seated = False
        self.finger_command = None
        self.trim = [0.] * len(rest)
        self.lease = Heartbeat(node.mock)
        self.arm = {s: node.create_publisher(JointTrajectory, TOPICS[s], 1) for s in SIDES}
        self.finger = node.create_publisher(Float64MultiArray, TOPICS['gripper'], 1)
        self.startup_deadline = None
        self.next_check = 0.
        self.last_stamp = 0
        self.last_stamp_change = time.monotonic()

    def align_supported_start(self, measured_rest, fresh):
        limits = self.node.limits[:-1]
        target = supported_arm_command(fresh[:-1], limits)
        if target == tuple(fresh[:-1]) and self.command[:-1] == measured_rest[:-1]:
            return
        self.node.pump(.05)
        actual, velocity = self.monitor()
        self.startup_interlock()
        if errors(actual, measured_rest)[0] > .03 or max(map(abs, velocity[:-1])) > .12:
            raise RuntimeError('arms left the supported pose before rest recovery')
        target = supported_arm_command(actual[:-1], limits, previous=fresh[:-1])
        affected = [i for i, q in enumerate(target)
                    if q != actual[i] or self.command[i] != measured_rest[i]]
        self.node.stage = 'supported_rest_recovery'
        report('supported_rest_recovery', joints=[name for i, name in enumerate((*ARM['left'], *ARM['right']))
                                                  if i in affected])
        # A single timed endpoint lets each JTC interpolate from its current
        # hold. The gripper and arms that need no correction keep their hold.
        duration = 2
        for side, offset in (('left', 0), ('right', 7)):
            if any(target[i] != actual[i] for i in range(offset, offset + 7)):
                point = JointTrajectoryPoint(positions=list(target[offset:offset + 7]),
                                             velocities=[0.] * 7, accelerations=[0.] * 7,
                                             time_from_start=Duration(sec=duration))
                self.arm[side].publish(JointTrajectory(joint_names=list(ARM[side]), points=[point]))
        self.command = (*target, self.command[-1])
        start = time.monotonic()
        stable_since = None
        while True:
            actual, velocity = self.monitor()
            if self.lease.lamp == b'RED':
                raise RuntimeError('operator requested a hold during supported rest recovery')
            bounded = supported_arm_command(actual[:-1], limits)
            outside = max(abs(q - actual[i]) for i, q in enumerate(bounded))
            if errors(actual, measured_rest)[0] > .03 or max(map(abs, velocity[:-1])) > .12:
                raise RuntimeError('arms left the supported pose during rest recovery')
            now = time.monotonic()
            error = max((abs(actual[i] - target[i]) for i in affected), default=0.)
            if now - start >= duration and outside <= REST_ENCODER_BAND and error <= REST_LIMIT_MARGIN:
                if stable_since is None:
                    stable_since = now
                elif now - stable_since >= .30:
                    report('supported_rest_recovered', max_outside_rad=outside)
                    return
            else:
                stable_since = None
            if now - start >= duration + 3.:
                raise TrackingLag(f'支撐起點修正未收斂。實測超界 {outside:.6f} rad，'
                                  f'與邊界目標相差 {error:.6f} rad。取物尚未開始。')
            self.node.pump(.025)

    def check_control(self):
        self.lease.check()
        if time.monotonic() >= self.next_check:
            self.node.ready(True)
            self.node.bus.sample(SIDES)
            self.next_check = time.monotonic() + .65
            self.lease.check()

    def startup_interlock(self):
        self.check_control()
        if self.lease.lamp == b'RED':
            raise RuntimeError('operator requested a hold at the supported start')

    def wait_for_lamp(self):
        self.lease.lamp = None
        report('awaiting_lamp', expected='GREEN', drive_status='16 enabled, holding measured rest')
        while self.lease.lamp is None and time.monotonic() < self.startup_deadline:
            self.wait(.1)

    def confirm_supported_start(self, rest):
        _, pose, velocity = self.node.state(startup_deadline=self.startup_deadline,
                                            poll=self.startup_interlock, require_pair=True)
        if errors(pose, rest)[0] > .03 or max(map(abs, velocity[:-1])) > .12:
            raise RuntimeError('arms must be stationary at the measured support pose before motion')
        self.startup_interlock()
        if time.monotonic() >= self.startup_deadline:
            raise RuntimeError('supported startup confirmation expired')
        self.startup_deadline = None
        return pose

    def monitor(self):
        self.check_control()
        if self.startup_deadline is None:
            stamp, actual, velocity = self.node.state()
        else:
            stamp, actual, velocity = self.node.state(startup_deadline=self.startup_deadline, poll=self.startup_interlock)
        now = time.monotonic()
        if stamp > self.last_stamp:
            self.last_stamp_change = now
            self.last_stamp = stamp
        if self.startup_deadline is None and now - self.last_stamp_change > .24:
            raise RuntimeError('encoder sequence stopped')
        a, g = errors(actual, self.command)
        if a > MAX_LEAD + .020 or g > .007:
            raise RuntimeError(f'tracking fault: arm={a:.4f}rad finger={g:.4f}m')
        if self.grip is not None and self.grip.hold is not None:
            self.grip.check(self.node.finger_sample)
        if self.seated:
            self.check_seat(actual)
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

    def follow(self, targets, speed=ARM_SPEED, finger_speed=FINGER_SPEED):
        path = Profile(self.command, [self.trimmed(q) for q in targets], speed, finger_speed,
                       rate=4. if self.node.mock else 1.)
        origin = self.node.get_clock().now().nanoseconds
        next_send = 0.
        covered = None
        smallest_overlap = None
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
            if t >= path.duration:
                break
            self.node.pump(.018)
        return smallest_overlap

    def settled(self, target, dwell=.80, precision=None):
        # Apply at most one smooth bias adjustment per stage, after a measured dwell.
        # Persist the bias through subsequent stages. Never trim gripper force or width.
        deadline = time.monotonic() + 14.
        since = first = quiet_since = None
        corrected = False
        while time.monotonic() < deadline:
            actual, velocity = self.monitor()
            now = time.monotonic()
            arm, finger = errors(actual, target)
            stable = max(map(abs, velocity[:-1])) <= .075
            if self.grip is not None and self.grip.hold is not None:
                finger = abs(actual[-1] - self.grip.width)
            pose_ok = not precision or self.at_pose(actual, precision)
            if stable and arm <= ARM_TOL and finger <= FINGER_TOL and pose_ok:
                if first is None or errors(actual, first)[0] > .007 or errors(actual, first)[1] > .00065:
                    since, first = now, actual
                if now - since >= dwell:
                    return actual
            else:
                since = first = None
            if not stable or (arm <= ARM_TOL and pose_ok):
                quiet_since = None
            elif quiet_since is None:
                quiet_since = now
            elif not corrected and now - quiet_since >= .95:
                for i, (wanted, measured) in enumerate(zip(target[:-1], actual)):
                    error = wanted - measured
                    if abs(error) > (.007 if precision and i >= 7 else .016):
                        cap = .036 if precision and i >= 7 else .030
                        delta = max(-cap, min(cap, .85 * error))
                        self.trim[i] = max(-.055, min(.055, self.trim[i] + delta))
                corrected = True
                self.follow([target], .014, FINGER_SPEED)
                report('endpoint_trim', offsets=self.trim[:-1])
            self.node.pump(.025)
        raise TrackingLag(f'endpoint did not settle: arm={arm:.4f}rad finger={finger:.4f}m')

    def at_pose(self, actual, target):
        distance, angle = self.node.tip_error(actual, target)
        if target == 'seat':
            return distance <= .004 and angle <= .03491
        return distance <= .007 and angle <= .05236

    def check_seat(self, actual):
        if not self.at_pose(actual, 'seat'):
            raise TrackingLag(f"left recorded release pose: position/orientation error {self.node.tip_error(actual, 'seat')}")

    def close_at_pickup(self, payload):
        baseline = {}
        end = time.monotonic() + .4
        while time.monotonic() < end:
            self.monitor()
            stamp, _, torque = self.node.finger_sample
            baseline[stamp] = torque
            self.node.pump(.022)
        if len(baseline) < 3:
            raise RuntimeError('not enough independent open-gripper effort samples')
        contact = Grip(baseline.values())
        start = self.command
        path = Profile(start, [(*start[:-1], PINCH)], finger_speed=.0035,
                       rate=2. if self.node.mock else 1.)
        began = time.monotonic()
        while time.monotonic() - began < path.duration + 2.:
            actual, _ = self.monitor()
            sample = self.node.finger_sample
            previous = self.command[-1]
            if contact.acquire(sample, previous):
                if payload == 'empty':
                    raise TrackingLag(f'空夾在單指 {sample[1]*1000:.2f} mm 處遇到持續阻力，已保持。'
                                      '請核對爪間物品與桌面。取用實物時選 --payload package。')
                self.grip = contact
                report('package_contact', width_m=contact.width, hold_m=contact.hold,
                       shaft_nm=sample[2], open_baseline_nm=contact.baseline)
                return contact.hold
            # Hold the issued width while confirming contact. If load disappears,
            # resume closing without sending more than PRELOAD ahead of the encoder.
            if contact.since is None:
                nominal = path.sample(time.monotonic() - began)[0][-1]
                width = max(PINCH, min(previous, max(nominal, actual[-1] - PRELOAD)))
                self.finger.publish(Float64MultiArray(data=[width]))
                self.finger_command = width
                self.command = (*start[:-1], width)
                if payload == 'empty' and width == PINCH and abs(actual[-1] - PINCH) <= FINGER_TOL:
                    return PINCH
                if payload == 'package' and actual[-1] < .004 and width < .003:
                    break
            self.node.pump(.022)
        if payload == 'empty':
            raise TrackingLag(f'空夾未完成，最後回授單指 {self.node.finger_sample[1]*1000:.2f} mm。'
                              '請核對爪間與支撐面。取用實物時選 --payload package。')
        raise TrackingLag('no sustained package contact at pickup; lift withheld')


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


def execute(node, rest, stages, payload, *, initial_command=None):
    # The operator confirms this stationary hanging position. Elbow/shoulder bounds
    # prevent a raised pose or a prior hold from being saved as natural rest.
    for offset in (0, 7):
        if any(abs(rest[offset+i]) > bound for i, bound in ((0, .20), (1, .20), (3, .28))):
            raise RuntimeError('start with both arms supported in natural rest')
    if initial_command is None:
        initial_command = rest
    player = Player(node, initial_command)
    node.pump(.5)
    for key, controller in (*CONTROLLER.items(), ('gripper', GRIPPER)):
        subscribers = node.get_subscriptions_info_by_topic(TOPICS[key])
        if not any((s.node_name, s.node_namespace) == (controller, '/') for s in subscribers):
            raise RuntimeError('command subscriber missing: ' + controller)
    node.ready()
    completed = []
    hold = PINCH
    stage_name = None
    motion_started = False
    try:
        player.lease.check()
        node.evidence('holding measured positions in native controllers', SIDES)
        node.ready(True)
        player.next_check = time.monotonic() + .5
        # Let the gravity compensation ramp at the original measured hold.
        player.startup_deadline = time.monotonic() + 120.
        player.wait(1.55)
        if not node.mock and os.environ.get('OPENARM_VERIFY_LED') == '1':
            player.wait_for_lamp()
            if player.lease.lamp != b'GREEN':
                if initial_command == rest:
                    player.settled(rest)
                release_at_rest(node, rest)
                raise RuntimeError('operator lamp confirmation absent or red; released at support')
            report('operator_observed_green')
        confirmed = player.confirm_supported_start(rest)
        motion_started = True
        player.align_supported_start(rest, confirmed)
        for stage in stages:
            stage_name = node.stage = stage.name
            report('stage', name=stage.name)
            if stage.name in ('lift','carry_to_shelf','seat_on_shelf','release_on_shelf'):
                if 'grasp' not in completed or (payload == 'package' and
                        (player.grip is None or player.grip.hold is None)):
                    raise TrackingLag('transport requires a verified pickup')
            if stage.name == 'release_on_shelf':
                if not completed or completed[-1] != 'seat_on_shelf':
                    raise RuntimeError('release requires a settled shelf pose')
                actual, _ = player.monitor()
                player.check_seat(actual)
                if player.grip is not None and player.grip.lost is not None:
                    raise TrackingLag('package contact unconfirmed at shelf')
                player.seated = True
                report('release_at_shelf', tip_xyz=node.tip(actual)[:3, 3].tolist(),
                       pose_error=node.tip_error(actual, 'seat'), payload=payload)
                player.grip = None
            if stage.name == 'grasp':
                if node.mock and payload == 'package':
                    node.fixture_width = .027  # declared offline contact fixture only
                hold = player.close_at_pickup(payload)
                overlap = None
            else:
                targets = [(*q[:-1], hold if q[-1] == PINCH else q[-1]) for q in stage.targets]
                overlap = player.follow(targets)
            target = stage.targets[-1]
            target = (*target[:-1], hold if target[-1] == PINCH else target[-1])
            dwell = {'left_alternate_view': 1.35, 'grasp': 1.20,
                     'seat_on_shelf': 1.20, 'release_on_shelf': 1.00}.get(stage.name, .80)
            precision = {'right_approach': 'pickup', 'seat_on_shelf': 'seat'}.get(stage.name)
            actual = player.settled(target, dwell=dwell, precision=precision)
            expected_width = player.grip.width if player.grip is not None else target[-1]
            if stage.name == 'release_on_shelf':
                player.seated = False
                node.fixture_width = None
            completed.append(stage.name)
            report('reached', name=stage.name, positions=actual, errors=errors(actual, (*target[:-1], expected_width)),
                   stationary_seconds=dwell, min_reference_overlap_s=overlap)
        actual, a = release_at_rest(node, rest)
        report('cycle_complete', payload=payload, grasps=1, package_grasps=int(payload == 'package'),
               empty_pinches=int(payload == 'empty'), shelf_releases=1, returned_to_rest=True,
               max_rest_error_rad=a, positions=actual)
    except BaseException as exc:
        if not isinstance(exc, OperatorStop) and not motion_started and not node.mock and not Path(__file__).with_name("released-at-rest").exists():
            try:
                release_at_rest(node, rest)
            except RuntimeError as release_error:
                report('release_unconfirmed', reason=str(release_error))
        report('interrupted', stage=stage_name, completed=completed, last_command=player.command,
               handover='Short segments stopped. Check live drive state and support before releasing.')
        raise
