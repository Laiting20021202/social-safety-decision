"""Replay synchronized smooth curves on the native JTCs with bounded stopping distance."""
from math import degrees
from collections import deque
import os
import secrets
import select
import time
from pathlib import Path

import numpy as np

from builtin_interfaces.msg import Duration
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from native import EMPTY_FEEDBACK_TIMEOUT, TOPICS, control_topic, report
from route import FEEDBACK_GUARD, REST_ENCODER_BAND, REST_LIMIT_MARGIN, supported_arm_command
from trajectory_profile import arm_window, Profile, ARM_SPEED, FINGER_SPEED, BRAKE, HORIZON, taught_arm_rate
from tracking import ToolProgress, tool_tolerance, TransitLag, TrackingProgress, ARM_TOL, MAX_LEAD, PAUSE_LEAD, TRANSIT_RATE, TRIM_STEP, EndpointCorrection
from active.hand_pause import DIRECT_RIGHT, LiftEndpoint, hand_transit, motion_state
from active.hand_stop import LiftHold
from active.open_seam import PHASES as OPEN_SEAM_PHASES
from grip import Grip, GripContactLost, LOAD_BAND, MAX_WIDTH, TAKEUP_BUDGET, PRELOAD, FIRM_LEAD, MAX_CLOSING_SHAFT, CLOSE_SPEED
from kinematics import ToolCorrection
from route import PINCH
from route import ARM, CONTROLLER, GRIPPER, SIDES

PERIOD = .10          # seconds between overlapping arm messages
FINGER_TOL = .0017

def seating_fingers_are_open(phase, width, target, upper):
    return (phase in OPEN_SEAM_PHASES and target >= .038
            and target-FINGER_TOL <= width <= upper+FINGER_TOL)



class TrackingLag(RuntimeError):
    """Feedback is available but the reference or endpoint was not tracked."""


def errors(actual, target):
    return max(abs(a-b) for a, b in zip(actual[:-1], target[:-1])), abs(actual[-1]-target[-1])


class OperatorStop(RuntimeError):
    """The operator requested a hold before the supported release."""


class Heartbeat:
    def __init__(self, mock, *, local=False):
        self.mock = mock
        self.local = local
        self.input = b""
        self.in_motion = False
        self.lamp = self.refill = self.resume = self.place = None
        self.temporal = None
        self.hand_guard = None
        self.last = time.monotonic()

    def check(self):
        if self.hand_guard is not None:
            self.hand_guard.check()
        if self.mock:
            return
        if select.select([0], [], [], 0)[0]:
            chunk = os.read(0, 4096)
            if not chunk:
                raise RuntimeError('operator connection closed; stopping at last short target')
            self.input += chunk
            while b'\n' in self.input:
                key, self.input = self.input.split(b'\n', 1)
                if key.startswith(b'TEMPORAL '):
                    from active.metric_lane import packet
                    item = packet(key)
                    if item and (self.temporal is None or item['stamp_ns'] > self.temporal['stamp_ns']):
                        self.temporal = item
                    continue
                if key == b'STOP':
                    raise OperatorStop('stop-all 已取消後續指令。')
                if key in (b'GREEN', b'RED'):
                    self.lamp = key
                    if self.in_motion and key == b'RED':
                        raise RuntimeError('operator requested a hold')
                elif key.startswith(b'PLACE-'):
                    self.place = key
                elif key.startswith(b'RESUME-'):
                    self.resume = key
                elif key in (b'NEXT2', b'NEXT3'):
                    self.refill = key
                if key == b'.' or key in (b'GREEN', b'RED'):
                    self.last = time.monotonic()
            if len(self.input) > 8192:
                raise RuntimeError('operator packet too large')
        if not self.local and time.monotonic() - self.last > 1.8:
            raise RuntimeError('operator heartbeat lost; stopping at last short target')


class Player:
    scene_resumes = 0

    def __init__(self, node, rest, *, arm_sides=SIDES, command_gripper=True):
        self.node = node
        self.active = vars(node).get('active_control')
        self.recovery_axes = ()
        self.command = rest
        self.grip = None
        self.release_epoch = None
        self.pickup_hold = None
        self.grip_recoveries = 0
        self.brake_pose = tuple(rest[:-1])
        self.taught = False
        self.scene_generation = self.scene_resumes = 0
        self.loaded_scale = 1.
        self.pickup_seal = None
        self.seated = False
        self.seat_anchor = None
        self.packet = 0
        self.finger_command = None
        self.trim = [0.] * len(rest)
        self.lease = Heartbeat(node.mock, local=getattr(node, 'ros_only', False) is True)
        self.arm = {s: node.create_publisher(JointTrajectory, control_topic(node, TOPICS[s]), 1) for s in arm_sides}
        self.finger = (node.create_publisher(Float64MultiArray, control_topic(node, TOPICS['gripper']), 1)
                       if command_gripper else None)
        guard = vars(node).get('hand_guard')
        if guard is not None:
            from active.hand_stop import GuardedPublisher
            self.lease.hand_guard = guard
            self.arm = {s: GuardedPublisher(guard, pub) for s, pub in self.arm.items()}
            if self.finger is not None:
                self.finger = GuardedPublisher(guard, self.finger)
        self.startup_deadline = None
        self.next_check = 0.
        self.last_stamp = 0
        self.arm_samples = deque(maxlen=192)
        self.feedback_stamp = 0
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
        self.recovery_axes = tuple(name for i, name in enumerate((*ARM['left'], *ARM['right']))
                                   if i in affected)
        report('supported_rest_recovery', joints=list(self.recovery_axes))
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

    def feedback(self, *, observe=True):
        self.check_control()
        if self.startup_deadline is None:
            stamp, actual, velocity = self.node.state()
        else:
            stamp, actual, velocity = self.node.state(startup_deadline=self.startup_deadline, poll=self.startup_interlock)
        now = time.monotonic()
        self.feedback_stamp = stamp
        if stamp > self.last_stamp:
            self.last_stamp_change = now
            self.last_stamp = stamp
            self.arm_samples.append((stamp, tuple(actual[:-1])))
        # Native.state still withholds frames older than 250 ms. Do not race
        # the empty-cycle freshness gate with the ordinary 240 ms watchdog.
        sequence_timeout = EMPTY_FEEDBACK_TIMEOUT if vars(self.node).get('empty_cycle') is True else .24
        if self.startup_deadline is None and now - self.last_stamp_change >= sequence_timeout:
            raise RuntimeError('encoder sequence stopped')
        for name, q, (lo, hi) in zip((*ARM['left'], *ARM['right']), actual, self.node.limits):
            if q < lo - FEEDBACK_GUARD or q > hi + FEEDBACK_GUARD:
                raise RuntimeError(f'{name} encoder outside the URDF range: {q:.4f} rad')
        a, g = errors(actual, self.command)
        if g > .007:
            raise RuntimeError(f'tracking fault: arm={a:.4f}rad finger={g:.4f}m')
        if vars(self.node).get('hand_guard') is not None:
            self.node.hand_guard.observer_still = (
                len(velocity) >= 7 and all(abs(v) <= .045 for v in velocity[:7]))
            self.node.hand_guard.pose = tuple(actual)
            self.node.hand_guard.check()
        if observe and getattr(self, 'active', None) is not None:
            return self.active.checkpoint(self, actual, velocity)
        return actual, velocity

    def monitor(self, *, endpoint=None):
        if endpoint is None:
            actual, velocity = self.feedback()
        else:
            guard = self.node.hand_guard
            guard.lift_endpoint = endpoint
            try:
                actual, velocity = self.feedback()
                # The camera callback may have paused after the first checkpoint.
                if guard.paused:
                    actual, velocity = self.active.checkpoint(self, actual, velocity)
            finally:
                guard.lift_endpoint = None
        if self.grip is not None and self.grip.hold is not None:
            sample = self.node.finger_sample
            phase = self.node.stage.rsplit('/', 1)[-1]
            regulating = self.grip.load_target is not None and phase in ('grasp', 'lift', 'carry_to_shelf')
            floor = max(PINCH, self.pickup_hold - TAKEUP_BUDGET) if regulating else None
            adjusting = self.grip.adjusting_since is not None
            try:
                command = self.grip.check(sample, takeup_floor=floor)
            except GripContactLost as error:
                if not self.taught or not self.packet or getattr(self.node, 'ros_only', False) is True:
                    raise
                self.recover_package(str(error))
                return self.feedback()
            if command is not None:
                try:
                    self.finger.publish(Float64MultiArray(data=[command]))
                except LiftHold:
                    return self.feedback()
                self.grip.hold = self.finger_command = command
                self.command = (*self.command[:-1], command)
            if regulating and adjusting != (self.grip.adjusting_since is not None):
                if self.grip.adjusting_since is not None or (self.grip.lost is None and sample[2] >= self.grip.load_target - LOAD_BAND):
                    event = 'package_grip_takeup' if self.grip.adjusting_since is not None else 'package_grip_reloaded'
                    report(event, stage=self.node.stage, width_m=sample[1], shaft_nm=sample[2],
                           hold_m=self.grip.hold, target_shaft_nm=self.grip.load_target)
        return actual, velocity

    def recover_package(self, reason):
        # The last published window already contains a finite, zero-speed tail.
        # During the handover only observe the arms and maintain the issued width.
        initial = self.grip
        started = time.monotonic()
        stopped_since = None
        rest_anchor = None
        token = None
        _, width, shaft = self.node.finger_sample
        report('package_contact_hold', stage=self.node.stage, packet=self.packet, reason=reason,
               width_m=width, hold_m=initial.hold, shaft_nm=shaft)
        while time.monotonic() - started < 60.:
            actual, velocity = self.feedback()
            now = time.monotonic()
            joint_speed = max(map(abs, velocity[:-1]))
            brake_error = max(abs(a-b) for a,b in zip(actual[:-1], self.brake_pose))
            # Keep the first measured, stationary pose as a fixed reference
            # across confirmations, so slow physical displacement cannot accumulate.
            if rest_anchor is not None:
                drift = max(abs(a-b) for a,b in zip(actual[:-1], rest_anchor))
                if drift > ARM_TOL or brake_error > MAX_LEAD:
                    raise TrackingLag(f'等待夾持確認時手臂確實偏移，已保持。相對停穩位置 {drift:.4f} rad，'
                                      f'相對煞停目標 {brake_error:.4f} rad，速度 {joint_speed:.3f} rad/s。')
            stationary = joint_speed <= .075 and brake_error <= MAX_LEAD
            if now - started < HORIZON + BRAKE or not stationary:
                if token is not None:
                    token = self.lease.resume = None
                    report('package_resume_confirmation_revoked', stage=self.node.stage, speed_rad_s=joint_speed,
                           brake_error_rad=brake_error, drift_rad=drift)
                    print('停穩確認已重查，舊確認碼已取消。請等新提示。', flush=True)
                stopped_since = None
            elif stopped_since is None:
                stopped_since = now
            elif now - stopped_since >= .30:
                if token is None:
                    if rest_anchor is None:
                        rest_anchor = actual[:-1]
                    token = 'RESUME-' + secrets.token_hex(2).upper()
                    self.lease.resume = None
                    report('awaiting_package_resume', stage=self.node.stage, packet=self.packet, token=token)
                    print(f'手臂已停穩。請目視確認袋子仍在兩指間、人手已離開路徑。'
                          f'確認後輸入 {token} 重新驗夾並繼續。若袋子已掉落，輸入 RED 結束本輪。', flush=True)
                elif self.lease.resume == token.encode():
                    self.lease.resume = None
                    break
            self.node.pump(.025)
        else:
            raise TrackingLag('夾持暫停 60 秒內未完成停穩與現場確認，已保持。')

        self.retension_package(initial)

    def retension_package(self, initial):
        # Re-use the verified pickup criteria. Total extra take-up per packet
        # is bounded relative to its first grasp, even after repeated pauses.
        witness = Grip([initial.baseline], min_width=initial.min_width, closing_from=initial.closing_from)
        floor = max(PINCH, self.pickup_hold - TAKEUP_BUDGET)
        command = initial.hold
        last_stamp = self.node.finger_sample[0]
        last = time.monotonic()
        deadline = last + 7.
        self.command = (*self.brake_pose, command)
        while time.monotonic() < deadline:
            actual, velocity = self.feedback()
            if max(map(abs, velocity[:-1])) > .075 or errors(actual, self.command)[0] > MAX_LEAD:
                raise TrackingLag('重新驗夾時手臂離開停留姿勢，已保持。')
            sample = self.node.finger_sample
            stamp, width, shaft = sample
            if stamp > last_stamp:
                now = time.monotonic()
                step = .0015 * min(.04, now - last)
                last, last_stamp = now, stamp
                if (not initial.min_width <= width <= MAX_WIDTH or width-command < .0006
                        or not 0. < shaft <= MAX_CLOSING_SHAFT):
                    raise TrackingLag(f'重新驗夾時接觸不足或扭矩超限，已保持。單指 {width*1000:.2f} mm，軸扭矩 {shaft:.2f} Nm')
                if witness.acquire(sample, command):
                    self.grip = witness
                    self.grip_recoveries += 1
                    report('package_contact_restored', stage=self.node.stage, packet=self.packet,
                           width_m=width, hold_m=command, shaft_nm=shaft)
                    return
                if witness.since is None and shaft < MAX_CLOSING_SHAFT:
                    narrower = max(floor, width - FIRM_LEAD, command - step)
                    if narrower < command:
                        command = narrower
                        self.finger.publish(Float64MultiArray(data=[command]))
                        self.finger_command = command
                        self.command = (*self.brake_pose, command)
            self.node.pump(.025)
        raise TrackingLag('重新驗夾未量到持續夾持，已在原處保持。')

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.node.pump(min(.04, end-time.monotonic()))
            self.monitor()

    def check_release_epoch(self):
        if self.release_epoch is not None and self.scene_resumes != self.release_epoch:
            from active.shelf_stop import RecheckRelease
            raise RecheckRelease()

    def send_window(self, path, elapsed, origin_ns):
        self.check_release_epoch()
        points, end = path.window(elapsed)
        lift = getattr(getattr(self, 'active', None), 'lift_guard', None)
        if lift is not None:
            lift.check_window(points)
        active = getattr(self, 'active', None)
        sides = ('left',) if lift is not None else ('left', 'right')
        if getattr(active, 'grasp_test', False) is True and lift is None:
            if active.phase in DIRECT_RIGHT:
                sides = ('right',)
            elif active.phase in ('natural_rest', 'left_shelf_view'):
                sides = ('left',)
        for side in sides:
            msg = arm_window(points, origin_ns, side)
            if lift is not None:
                self.lease.check()
                if self.active.sweep is None:
                    lift.stop('Missing validated lift sweep')
                lift.check_scene(self.active, self, lift.actual)
            self.arm[side].publish(msg)
        if active is not None and getattr(active, 'sweep', None) is not None:
            # The commanded controllers accepted this window. Its end is future motion.
            active.sweep.sent_time = elapsed
        self.brake_pose = tuple(points[-1][1][:-1])
        return end

    def trimmed(self, target):
        if self.grip is not None and self.grip.hold is not None and self.release_epoch is None:
            target = (*target[:-1], self.grip.hold)
        return tuple(min(hi, max(lo, q + correction))
                     for q, correction, (lo, hi) in zip(target, self.trim, self.node.limits))

    def wait_for_response(self):
        # The native controller holds the endpoint of its buffered segment. Keep
        # reading encoders without sending another target while a drive catches up.
        start = last_progress = time.monotonic()
        best = float('inf')
        recovery = (self.grip_recoveries, self.scene_resumes)
        while True:
            actual, _ = self.monitor()
            if recovery != (self.grip_recoveries, self.scene_resumes):
                recovery = (self.grip_recoveries, self.scene_resumes)
                start = last_progress = time.monotonic()
                best = float('inf')
            lead, _ = errors(actual, self.command)
            if lead <= MAX_LEAD - .010:
                return
            now = time.monotonic()
            if lead < best - .002:
                best, last_progress = lead, now
            if now - last_progress > 9. or now - start > 55.:
                raise TrackingLag(f'{self.node.stage}: buffered position did not converge, remaining {lead:.4f} rad')
            self.node.pump(.025)

    def follow_grasp_waypoints(self, targets, side):
        """Start each taught span at its measured position and carry residual into the next target."""
        axes = slice(0, 7) if side == 'left' else slice(7, 14)
        fixed = slice(7, 14) if side == 'left' else slice(0, 7)
        self.trim[fixed] = [0.] * 7
        correction = EndpointCorrection()
        active = getattr(self, 'active', None)
        if side == 'right' and getattr(active, 'grasp_test', False) is True and active.phase == 'release_on_shelf':
            from active.shelf_stop import RecheckRelease

            actual, _ = self.monitor()
            self.check_release_epoch()
            if not self.at_pose(actual, 'seat'):
                raise RecheckRelease()
            self.trim[axes] = [0.] * 7
            self.command = (*actual[:-1], self.command[-1])
            self.follow([(*self.command[:-1], targets[-1][-1])])
            return
        if side == 'left' and getattr(active, 'grasp_test', False) is True and active.phase == 'natural_rest':
            # This collision-checked return is a single polyline. A per-knot
            # endpoint correction can turn the camera back into the shelf.
            self.trim[:] = [0.] * len(self.trim)
            self.follow(targets)
            return
        if (vars(self.node).get("isaac_hand_trial") and side == 'right'
                and active is not None and active.phase == 'carry_to_shelf'):
            # Keep the nominal carry polyline and validate its entire remaining suffix.
            actual, _ = self.monitor()
            start = [min(hi, max(lo, q)) for q, (lo, hi) in zip(actual, self.node.limits)]
            self.trim[axes] = [0.] * 7
            self.command = (*start[:14], self.command[-1])
            self.follow([(*start[:7], *target[7:]) for target in targets])
            return
        registered_landing = (side == 'right' and getattr(active, 'placement_rise', 0.)
                              and active.phase == 'seat_on_shelf')
        # The post-release return was just planned from the measured withdrawal.
        # Carrying a previous endpoint offset can steer a fingertip back into stock.
        unloaded_retreat = (side == "right" and getattr(active, "phase", None) in
                            ("release_lower_seam", "clear_shelf", "return_wrist"))
        if unloaded_retreat:
            self.trim[axes] = [0.]*7
        remaining = list(targets)
        while remaining:
            target = remaining.pop(0)
            actual, _ = self.monitor()
            start = list(self.command)
            measured = [min(hi, max(lo, q)) for q, (lo, hi) in zip(actual, self.node.limits)]
            start[axes] = measured[axes]
            if side == 'left':
                target = (*target[:7], *start[7:])
            else:
                # The left JTC is holding. Include its measured stance in the right-arm sweep.
                start[:7] = measured[:7]
                target = (*measured[:7], *target[7:])
            self.command = tuple(start)
            try:
                self.follow([target])
            except ValueError as exc:
                from active.pouch import CARRY_TRIM_FRACTIONS, pouch_hits_reference, pouch_hits_shelf

                if not (side == 'right' and active is not None and active.phase == 'carry_to_shelf'
                        and active.loaded and (pouch_hits_shelf(exc) or pouch_hits_reference(exc))):
                    raise
                shelf_blocked = pouch_hits_shelf(exc)
                if not shelf_blocked and any(self.trim[axes]):
                    # A compensating offset can put an otherwise clear taught point inside the other pouch.
                    offsets = np.asarray(self.trim[axes])
                    accepted = False
                    for fraction in CARRY_TRIM_FRACTIONS:
                        self.trim[axes] = (offsets * fraction).tolist()
                        actual, _ = self.monitor()
                        joints = [min(hi, max(lo, q)) for q, (lo, hi) in zip(actual[:14], self.node.limits)]
                        self.command = (*joints, self.command[-1])
                        target = (*joints[:7], *target[7:])
                        try:
                            self.follow([target])
                        except ValueError as retry:
                            if pouch_hits_shelf(retry):
                                shelf_blocked = True
                                break
                            if not pouch_hits_reference(retry):
                                raise
                        else:
                            report('carry_trim_adapted', fraction=fraction, obstacle='reference_pouch')
                            accepted = True
                            break
                    if accepted:
                        continue
                actual, _ = self.monitor()
                suffix = [q[7:14] for q in (target, *remaining)]
                path = active.refine_carry([actual[7:14], *suffix], shelf_first=shelf_blocked)
                if len(path) == len(suffix) + 1 and np.allclose(path[1:], suffix, atol=1e-7, rtol=0):
                    raise
                remaining = active.targets('right', path[1:], target[-1])
                continue
            if registered_landing or unloaded_retreat:
                # Each next span starts at feedback. Only the terminal TCP servo
                # may add a new landing correction, validated before publishing.
                continue
            actual, _ = self.monitor()
            offsets = correction.step(target, actual, self.trim, self.node.limits)
            self.trim[axes] = offsets[axes]

    def follow(self, targets, speed=ARM_SPEED, finger_speed=FINGER_SPEED, *, correcting=False):
        remaining = list(targets)
        smallest_overlap = None
        nominal_rate = requested_arm_scale = 1.
        trial = vars(self.node).get('isaac_hand_trial')
        if self.taught and not correcting and speed == ARM_SPEED:
            phase = self.node.stage.rsplit('/', 1)[-1]
            nominal_rate = taught_arm_rate(phase)
            if trial is not None and phase == 'carry_to_shelf':
                requested_arm_scale = trial['arm_speed_scale']
        active = getattr(self, 'active', None)
        grasp_test = getattr(active, 'grasp_test', False) is True
        left_return = grasp_test and active.phase == 'natural_rest' and not correcting
        carrying = active is not None and active.phase == 'carry_to_shelf' and not correcting
        detour_phase = carrying or (active is not None and active.phase == 'right_approach'
                                     and not correcting)
        slowdowns = active.carry_slowdowns if carrying else 0
        missed_windows = 0
        while remaining:
            if active is not None and not correcting:
                active.hand_goal = remaining[-1] if detour_phase else None
            arm_rate = max(1., nominal_rate * .75**slowdowns)
            velocity_limit = min(speed, .025) if slowdowns and arm_rate == 1. else speed
            options = {}
            if getattr(self, 'active', None) is not None and self.active.phase in (
                    'left_observe', 'left_aim', 'taught_start', 'carry_to_shelf',
                    'withdraw_from_shelf', 'return_wrist', 'natural_rest'):
                options = {'stop_at_knots': True}
            if left_return:
                actual, _ = self.monitor()
                measured = [min(hi, max(lo, q)) for q, (lo, hi) in zip(actual[:14], self.node.limits)]
                self.command = (*measured, self.command[-1])
                commands = [(*q[:7], *self.command[7:]) for q in remaining]
            else:
                commands = [self.trimmed(q) for q in remaining]
            arm_scale = requested_arm_scale
            if arm_scale != 1. and np.ptp([self.command[-1], *(q[-1] for q in commands)]) > 1e-10:
                arm_scale = 1.
            path = Profile(self.command, commands, velocity_limit, finger_speed, rate=4. if self.node.mock else 1.,
                           arm_rate=arm_rate, arm_time_scale=arm_scale, **options)
            path.correcting = correcting
            if detour_phase:
                active.hand_remaining = remaining
                active.hand_rates = (velocity_limit, finger_speed, arm_rate)
            if getattr(self, 'active', None) is not None:
                try:
                    valid = self.active.validate(path)
                except ValueError as exc:
                    if grasp_test and active.phase in ('return_wrist', 'natural_rest'):
                        report('return_profile_rejected', phase=active.phase, start=list(path.sample(0.)[0]),
                               targets=commands, trim=self.trim, reason=str(exc))
                    raise
                if not valid:
                    remaining = self.active.resume(remaining, correcting=correcting)
                    continue
            if trial is not None:
                self.node.isaac_experiment_event(
                    'arm_profile', arm_speed_scale=arm_scale, arm_rate=arm_rate,
                    velocity_limit_rad_s=velocity_limit * arm_rate * arm_scale,
                    planned_duration_s=path.duration, window_s=path.horizon, brake_s=path.brake,
                    route_id=getattr(getattr(active, 'sweep', None), 'experiment_id', None))
            origin = self.node.get_clock().now().nanoseconds
            next_send = next_progress = 0.
            covered = None
            response = TrackingProgress()
            pace = TransitLag() if carrying and self.taught else None
            tool = None
            if not grasp_test and not correcting and active is not None and active.phase in (
                    'right_approach', 'lift', 'carry_to_shelf', 'seat_on_shelf'):
                tool = ToolProgress(self.active.phase)
            recovery = self.grip_recoveries
            scene_epoch = self.scene_resumes
            while True:
                guard = getattr(self.node, 'hand_guard', None)
                # Endpoint trims run their own validated profile. The empty
                # observer still has one publisher and the same brake tail.
                carry_trim = (correcting and active is not None and active.phase == 'carry_to_shelf'
                              and active.loaded and guard is not None and guard.stop_only and guard.auto_resume
                              and self.grip is not None and self.grip.hold is not None and self.grip.lost is None)
                recoverable = (guard is not None and active is not None
                               and (not correcting or carry_trim or guard.grasp_test
                                    or getattr(active, 'lift_guard', None) is not None)
                               and hand_transit(active, guard)
                               and active.transit and active.sweep is not None)
                if recoverable:
                    previous_polling = guard.polling_transit
                    if detour_phase:
                        active.hand_remaining = [q for knot, q in zip(path.knots[1:], remaining)
                                                 if knot > (covered or 0.) + 1e-8]
                    guard.polling_transit = True
                try:
                    actual, velocity = self.monitor()
                finally:
                    if recoverable:
                        guard.polling_transit = previous_polling
                now_ns = self.node.get_clock().now().nanoseconds
                elapsed = (now_ns - origin) * 1e-9
                if elapsed < 0.:
                    raise RuntimeError('ROS clock moved backward')
                if self.scene_resumes != scene_epoch:
                    through = covered if covered is not None else 0.
                    endpoint = remaining[-1]
                    remaining = [q for knot,q in zip(path.knots[1:],remaining) if knot>through+1e-8]
                    if getattr(self, 'active', None) is not None:
                        remaining = self.active.resume(remaining or [endpoint], correcting=correcting)
                        break
                    raise TrackingLag('unexpected scene change during a legacy segment')
                if self.grip_recoveries != recovery:
                    # Only the segment sent before the pause ran. Continue from
                    # its held brake pose, with a new clock and zero initial speed.
                    through = covered if covered is not None else 0.
                    # The brake tail replaces the spline beyond 'covered'. A turn
                    # inside that tail is still an unissued waypoint.
                    remaining = [q for knot, q in zip(path.knots[1:], remaining) if knot > through + 1e-8]
                    break
                if covered is None:
                    # Start at the first measured hold even when the initial
                    # controller inventory took time to return.
                    origin = self.node.get_clock().now().nanoseconds
                    elapsed = 0.
                t = min(elapsed, path.duration)
                reference = tuple(path.sample(t)[0])
                # The arm spline can predate a grip adjustment. Only the live
                # contact controller owns finger width until measured release.
                if self.grip is not None and self.release_epoch is None:
                    reference = (*reference[:-1], self.grip.hold)
                if self.seated and not correcting and not self.at_pose(actual, 'seat'):
                    if grasp_test and active.phase == 'release_on_shelf':
                        if self.release_epoch is not None:
                            from active.shelf_stop import RecheckRelease

                            raise RecheckRelease()
                        self.check_seat(actual)
                    # Freeze opening at the last published width while the arm
                    # re-establishes the registered support pose.
                    frozen = (*self.seat_anchor[:-1], self.command[-1])
                    report('shelf_pose_catch_up', packet=self.packet, finger_m=frozen[-1])
                    self.settled(frozen, dwell=.30, precision='seat', hold_width=True)
                    break
                desired = tuple(q - bias for q, bias in zip(reference, self.trim))
                lag, _ = errors(actual, desired)
                lead, _ = errors(actual, reference)
                if not grasp_test and covered is None and lead > MAX_LEAD:
                    report('waiting_for_encoder_response', stage=self.node.stage, max_error_rad=lead)
                    self.wait_for_response()
                    slowdowns += 1
                    break
                expired = covered is not None and covered < path.duration and elapsed >= covered
                if grasp_test:
                    lagging = False
                elif self.taught and not correcting:
                    lagging = response.lagging(time.monotonic(), actual[:-1], desired[:-1])
                else:
                    lagging = not correcting and lag > PAUSE_LEAD
                drift = (tool is not None and covered is not None and not expired and t < path.duration
                         and tool.drifting(time.monotonic(), self.last_stamp, self.node.tip, actual, desired))
                catch_up = (not grasp_test and lead > MAX_LEAD) or lagging or drift
                if covered is not None and (expired or (t < path.duration and catch_up)):
                    motion_state(self.node, "tracking_hold")
                    # Both JTCs already have the same finite braking tail. Let it
                    # finish before starting a new spline with zero derivatives.
                    finish = path.duration if covered == path.duration else covered + path.brake
                    self.command = (*self.brake_pose, self.command[-1])
                    self.wait(max(0., finish - elapsed))
                    if expired:
                        missed_windows += 1
                        if missed_windows >= 3:
                            raise TrackingLag(f'{self.node.stage}: three successive command windows expired; holding')
                    waypoint = tuple(q - d for q, d in zip(self.command[:-1], self.trim)) + (self.command[-1],)
                    if not self.node.mock:
                        print(f'【追蹤修正】{self.node.stage}　等待跟上目標，修正後重新驗路。', flush=True)
                    report('tracking_catch_up', stage=self.node.stage, max_error_rad=lag, arm_rate=arm_rate,
                           reason='window_elapsed' if expired else 'tool_drift' if drift else 'joint_tracking')
                    # The braking tail replaced the taught curve beyond covered.
                    remaining = [q for knot, q in zip(path.knots[1:], remaining) if knot > covered + 1e-8]
                    if correcting:
                        if not grasp_test:
                            self.wait_for_response()
                    elif tool is not None and not expired:
                        remaining = self.active.correct_tracking(waypoint, remaining, tool)
                    else:
                        self.settled(waypoint, dwell=.25)
                        if (active is not None and remaining and not expired
                                and active.phase in ('taught_start', 'return_wrist')
                                and guard is not None):
                            # connect() samples the stopped encoders, then validate()
                            # checks the rebuilt, compensated spline before publication.
                            remaining = active.resume(remaining)
                    slowdowns += 1
                    break
                if not self.node.mock and elapsed >= next_progress:
                    status = (active.motion_status(actual, desired, velocity, velocity_limit * arm_rate)
                              if active is not None else '')
                    mode = '追蹤微調中' if correcting else '減速搬運中' if carrying and slowdowns else '執行中'
                    print(f'【{mode}】{self.node.stage}  {t:.1f}/{path.duration:.1f} 秒  '
                          f'左肘 {degrees(actual[3]):.1f}°／右肘 {degrees(actual[10]):.1f}°  '
                          f'最大關節偏差 {degrees(lag):.1f}°{status}', flush=True)
                    next_progress = elapsed + (1. if active is not None else 10.)
                slowdown = None
                if pace is not None and covered is not None and path.slow_knot is None:
                    stamp, q, v = (vars(self.node).get('encoder_sample')
                                   or (self.feedback_stamp, actual, velocity))
                    if (origin <= stamp == self.feedback_stamp == self.last_stamp
                            and -.025 <= (now_ns - stamp) * 1e-9 <= .08):
                        position, speed_ref, _ = path.sample((stamp - origin) * 1e-9)
                        slowdown = pace.update(stamp, q[7:14], position[7:14], v[7:14], speed_ref[7:14])
                if elapsed >= next_send and t < path.duration:
                    if slowdown is not None and path.slow_after(max(covered, t + path.horizon) + path.brake):
                        # Identical checked geometry. Update the time axis used
                        # by hand forecasts before sending the first new window.
                        if active.sweep is not None and active.sweep.times is not None:
                            active.sweep.times = path.retimed(active.sweep.times)
                        if guard is not None:
                            guard.checked = None
                        axis, error = slowdown
                        report('tracking_retimed', stage=self.node.stage, joint=ARM['right'][axis],
                               error_rad=error, rate_scale=TRANSIT_RATE, start_s=path.slow_knot)
                    if covered is not None and covered < path.duration:
                        overlap = covered - elapsed
                        missed_windows = 0
                        smallest_overlap = overlap if smallest_overlap is None else min(smallest_overlap, overlap)
                    # A single-arm command can be withheld without a partial
                    # send. Leave covered unchanged and enter the hand hold.
                    lifting = recoverable and getattr(active, 'lift_guard', None) is not None
                    resume_guarded = lifting or (recoverable and guard.grasp_test)
                    if resume_guarded:
                        previous_polling = guard.polling_transit
                        guard.polling_transit = True
                    try:
                        first_window = covered is None
                        covered = self.send_window(path, t, origin)
                        if first_window:
                            motion_state(self.node, "issued")
                    except LiftHold:
                        if not resume_guarded:
                            raise
                        continue
                    finally:
                        if resume_guarded:
                            guard.polling_transit = previous_polling
                    next_send = elapsed + PERIOD / path.window_scale
                if getattr(active, 'lift_guard', None) is None and (
                        self.finger_command is None or abs(reference[-1] - self.finger_command) > .000008):
                    self.check_release_epoch()
                    try:
                        self.finger.publish(Float64MultiArray(data=[reference[-1]]))
                    except LiftHold:
                        if not grasp_test:
                            raise
                        continue
                    if self.release_epoch is not None and reference[-1] > self.grip.hold + .000008:
                        # The guarded publisher accepted the first opening command.
                        self.release_epoch, self.grip = None, None
                        active.loaded = False
                    self.finger_command = reference[-1]
                self.command = reference
                if t >= path.duration:
                    return smallest_overlap
                # Sample live RGB and encoder interlocks between commands.
                # Keep the existing JTC publish cadence and braking envelope.
                self.node.pump(.010 if active is not None and not self.node.mock else .018)
        return smallest_overlap

    def arm_stationary(self, velocity, limit):
        speed = max(map(abs, velocity[:-1]))
        if speed <= limit:
            return True
        if not np.isfinite(speed) or getattr(getattr(self, "active", None), "grasp_test", False) is not True:
            return False
        # A native state can retain the last moving velocity after the encoders settle.
        # Require fresh, contiguous position samples from both arms for that case.
        samples = [(t, q) for t, q in self.arm_samples if self.last_stamp-t <= 400_000_000]
        if len(samples) < 4 or samples[-1][0]-samples[0][0] < 300_000_000:
            return False
        stamps, poses = zip(*samples)
        return np.max(np.diff(stamps)) <= 100_000_000 and np.max(np.ptp(poses, axis=0)) <= .0015

    def settled(self, target, dwell=.80, precision=None, *, hold_width=False, lift_endpoint=False):
        endpoint = None
        correction = EndpointCorrection()
        tool_correction = ToolCorrection()
        grasp_test = getattr(getattr(self, 'active', None), 'grasp_test', False) is True
        started = last_progress = time.monotonic()
        next_trim = started + .65
        since = first = quiet_since = None
        best = float('inf')
        recovery = (self.grip_recoveries,self.scene_resumes)
        while True:
            if endpoint is not None and endpoint.ready(self.last_stamp):
                actual, velocity = self.monitor(endpoint=endpoint)
            else:
                actual, velocity = self.monitor()
            now = time.monotonic()
            if lift_endpoint:
                route = self.node.hand_guard.route
                if endpoint is None or route is not endpoint.route:
                    endpoint = LiftEndpoint(self, route, actual)
                if route is None or not endpoint.stable(self, actual, velocity):
                    endpoint = None
            if recovery != (self.grip_recoveries,self.scene_resumes):
                endpoint = None
                next_trim = now + .65
                recovery = (self.grip_recoveries,self.scene_resumes)
                started = last_progress = now
                since = first = quiet_since = None
                best = float('inf')
            arm, finger = errors(actual, target)
            stable = self.arm_stationary(velocity, .075)
            if self.grip is not None and self.grip.hold is not None:
                finger = abs(actual[-1] - self.grip.width)
            finger_ready = finger <= FINGER_TOL
            if grasp_test and seating_fingers_are_open(
                    self.active.phase, actual[-1], target[-1], self.node.limits[-1][1]):
                # The film can widen unloaded fingers during the push. Require
                # a measured open jaw and the normal stationary arm dwell.
                finger_ready = True
            if self.grip is not None and self.grip.load_target is not None:
                # Jaw position can change under a soft, still-loaded pouch.
                # The grip monitor checks width, load and deflection; the dwell
                # below additionally requires the measured finger to settle.
                finger_ready = self.grip.lost is None
                if self.node.stage.endswith('/grasp'):
                    finger_ready = finger_ready and self.node.finger_sample[2] >= self.grip.load_target - LOAD_BAND
            if hold_width:
                finger_ready = True
                finger = 0.  # Maintain the issued width while solving only the arm pose.
            pose_ok = not precision or self.at_pose(actual, precision)
            if grasp_test and self.active.phase == 'release_on_shelf' and not pose_ok:
                self.check_seat(actual)
            # For the workstation replay, handoff depends on a stationary arm and the task's TCP/grip.
            arm_ready = grasp_test or arm <= ARM_TOL
            if stable and arm_ready and finger_ready and pose_ok:
                if first is None or errors(actual, first)[0] > .007 or errors(actual, first)[1] > .00065:
                    since, first = now, actual
                if now - since >= dwell:
                    return actual
            else:
                since = first = None
            score = max(0. if grasp_test else arm / ARM_TOL, 0. if finger_ready else finger / FINGER_TOL)
            if precision:
                distance, angle = self.node.tip_error(actual, precision)
                xyz_tol, ang_tol = tool_tolerance(precision)
                score = max(score, distance / xyz_tol, angle / ang_tol)
            if score < best - .06:
                best, last_progress = score, now
            if now - last_progress > 9. or now - started > 55.:
                detail = f' TCP={distance*1000:.2f}mm/{degrees(angle):.2f}deg' if precision else ''
                worst = max(range(14), key=lambda i: abs(target[i] - actual[i]))
                joint = ARM[SIDES[worst // 7]][worst % 7]
                report('tracking_residual', stage=self.node.stage, joint=joint,
                       target_rad=target[worst], measured_rad=actual[worst],
                       commanded_rad=self.command[worst], trim_rad=self.trim[worst],
                       stationary=bool(stable), peak_reported_rad_s=max(map(abs, velocity[:-1])),
                       finger_ready=bool(finger_ready), pose_ok=bool(pose_ok))
                raise TrackingLag(f'{self.node.stage}: tracking did not converge; arm={arm:.4f}rad finger={finger:.4f}m{detail} joint={joint}')
            if not stable or (arm_ready and pose_ok):
                quiet_since = None
            elif quiet_since is None:
                quiet_since = now
            elif now >= next_trim and now - quiet_since >= .45:
                if precision and not pose_ok and arm_ready:
                    offsets = tool_correction.step(self.node.tip, self.node.precision_frames[precision],
                                 target, actual, self.trim, self.node.limits, ARM_TOL, TRIM_STEP, MAX_LEAD)
                else:
                    offsets = correction.step(target, actual, self.trim, self.node.limits, bool(precision))
                if offsets != self.trim:
                    endpoint = None
                    previous_trim = self.trim
                    self.trim = offsets
                    try:
                        self.follow([target], .014, FINGER_SPEED, correcting=True)
                    except ValueError:
                        # A rejected servo target must not bias the next measured replan.
                        self.trim = previous_trim
                        raise
                    report('endpoint_trim', stage=self.node.stage, offsets=self.trim[:-1], error_before_rad=arm,
                           tcp_error_before_mm=round(distance*1000, 2) if precision else None,
                           tcp_error_before_deg=round(degrees(angle), 2) if precision else None)
                next_trim = time.monotonic() + .65
                quiet_since = None
            self.node.pump(.025)

    def at_pose(self, actual, target):
        distance, angle = self.node.tip_error(actual, target)
        xyz_tol, ang_tol = tool_tolerance(target)
        return distance <= xyz_tol and angle <= ang_tol

    def check_seat(self, actual):
        if not self.at_pose(actual, 'seat'):
            raise TrackingLag(f"left recorded release pose: position/orientation error {self.node.tip_error(actual, 'seat')}")

    def await_refill(self, packet):
        if self.node.mock:
            report('refill_modelled', packet=packet)
            return
        self.lease.check()
        self.lease.refill = None
        wanted = f'NEXT{packet}'
        def confirm_clear():
            measured, speed = self.monitor()
            tip = self.node.tip(measured)[:2, 3]
            distance = sum((tip - self.node.feed_frames[packet][:2]) ** 2) ** .5
            if distance <= .12 or max(map(abs, speed[:-1])) > .075:
                raise TrackingLag('refill area is not clear of the stationary tool')
        confirm_clear()
        report('awaiting_refill', packet=packet)
        print(f'右爪已離開補料區。請目視確認第 {packet-1} 包已站穩，再放第 {packet} 包。'
              f'手離開後輸入 {wanted}。前一包倒下可輸入 RED 保持。', flush=True)
        while self.lease.refill != wanted.encode():
            self.node.pump(.04)
            confirm_clear()
        self.lease.refill = None
        report('refill_confirmed', packet=packet)

    def close_at_pickup(self, payload):
        baseline = {}
        baseline_epoch = self.scene_resumes
        end = time.monotonic() + .4
        while time.monotonic() < end:
            self.monitor()
            if baseline_epoch != self.scene_resumes:
                baseline.clear()
                baseline_epoch = self.scene_resumes
                end = time.monotonic() + .4
            stamp, _, torque = self.node.finger_sample
            baseline[stamp] = torque
            self.node.pump(.022)
        if len(baseline) < 3:
            raise RuntimeError('not enough independent open-gripper effort samples')
        firm = payload == 'package' and bool(self.packet)
        opening = self.node.finger_sample[1]
        if getattr(self.node, 'ros_only', False) is True:
            from grip import PositionGrip

            contact = PositionGrip(opening)
        else:
            contact = Grip(baseline.values(), min_width=.0045 if self.packet else .008,
                           closing_from=opening if firm else None)
        start = self.command
        path = Profile(start, [(*start[:-1], PINCH)], finger_speed=CLOSE_SPEED,
                       rate=2. if self.node.mock else 1.)
        began = last = time.monotonic()
        scene_epoch = self.scene_resumes
        closure_rate = CLOSE_SPEED * (2. if self.node.mock else 1.)
        while True:
            actual, _ = self.monitor()
            sample = self.node.finger_sample
            previous = self.command[-1]
            now = time.monotonic()
            if self.scene_resumes != scene_epoch:
                began += now-last
                scene_epoch = self.scene_resumes
                last = now
                contact.since = contact.anchor = None
            if now - began >= path.duration + 3.:
                break
            step = closure_rate * min(.08, max(0., now - last))
            last = now
            if contact.acquire(sample, previous):
                if payload == 'empty':
                    raise TrackingLag(f'空夾在單指 {sample[1]*1000:.2f} mm 處遇到持續阻力，已保持。'
                                      '請核對爪間物品與桌面。取用實物時選 --payload package。')
                self.grip = contact
                self.pickup_hold = contact.hold
                report('package_contact', packet=self.packet, width_m=contact.width, hold_m=contact.hold,
                       shaft_nm=sample[2] if isinstance(contact, Grip) else None,
                       open_baseline_nm=getattr(contact, 'baseline', None), opening_m=opening)
                return contact.hold
            # Hold the issued width while confirming contact. If load disappears,
            # resume closing without sending more than PRELOAD ahead of the encoder.
            if contact.since is None and (not firm or sample[2] < MAX_CLOSING_SHAFT):
                nominal = path.sample(now - began)[0][-1]
                lead = FIRM_LEAD if firm else PRELOAD
                width = max(PINCH, min(previous, max(nominal, actual[-1] - lead, previous - step)))
                try:
                    self.finger.publish(Float64MultiArray(data=[width]))
                except LiftHold:
                    continue
                self.finger_command = width
                self.command = (*start[:-1], width)
                if payload == 'empty' and width == PINCH and abs(actual[-1] - PINCH) <= FINGER_TOL:
                    return PINCH
                if payload == 'package' and width == PINCH and actual[-1] <= PINCH + FINGER_TOL:
                    break
            self.node.pump(.022)
        if payload == 'empty':
            raise TrackingLag(f'空夾未完成，最後回授單指 {self.node.finger_sample[1]*1000:.2f} mm。'
                              '請核對爪間與支撐面。取用實物時選 --payload package。')
        _, width, shaft = self.node.finger_sample
        raise TrackingLag(f'no sustained package contact at pickup; lift withheld. '
                          f'單指 {width*1000:.2f} mm、目標 {self.command[-1]*1000:.2f} mm、軸扭矩 {shaft:.2f} Nm')


def finish_at_rest(node, rest, *, keep_driver=False):
    node.ready(True)
    _, current, velocity = node.state()
    if errors(current, rest)[0] > .055 or max(map(abs, velocity[:-1])) > .10:
        raise RuntimeError('drive release requires the stationary recorded support pose')
    if keep_driver:
        report('existing_driver_holding_at_rest')
        return current, errors(current, rest)[0]
    actual = node.power_down_at_rest()
    a, _ = errors(actual, rest)
    if a > .06:
        raise RuntimeError(f'arms settled away from the original supported rest ({a:.4f}rad)')
    if not node.mock:
        Path(__file__).with_name("released-at-rest").touch(exist_ok=False)
    return actual, a


def execute(node, rest, stages, payload, *, keep_driver=False, initial_command=None):
    direct = vars(node).get('direct_start', False)
    if direct and not keep_driver:
        raise RuntimeError('direct start requires retaining the existing driver')
    # The operator confirms this stationary hanging position. Elbow/shoulder bounds
    # prevent a raised pose or a prior hold from being saved as natural rest.
    for offset in (0, 7):
        if any(abs(rest[offset+i]) > bound for i, bound in ((0, .20), (1, .20), (3, .28))):
            raise RuntimeError('start with both arms supported in natural rest')
    if initial_command is None:
        initial_command = rest
    player = Player(node, initial_command)
    player.taught = any(stage.packet for stage in stages)
    node.pump(.5)
    if getattr(node, 'ros_only', False) is True:
        node.wait_direct_ready()
    else:
        for key, controller in (*CONTROLLER.items(), ('gripper', GRIPPER)):
            subscribers = node.get_subscriptions_info_by_topic(control_topic(node, TOPICS[key]))
            if not any((s.node_name, s.node_namespace) == (controller, vars(node).get('control_namespace', '/'))
                       for s in subscribers):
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
        if not node.mock and os.environ.get('OPENARM_VERIFY_LED') == '1' and not direct:
            player.wait_for_lamp()
            if player.lease.lamp != b'GREEN':
                if keep_driver:
                    raise RuntimeError('燈號未確認為綠燈，原生控制器保持原狀。')
                if initial_command == rest:
                    player.settled(rest)
                finish_at_rest(node, rest)
                raise RuntimeError('operator lamp confirmation absent or red; released at support')
            report('operator_observed_green')
        if keep_driver:
            node.existing_hold(rest)
            player.lease.check()
        if direct:
            command = 'grasp-test' if os.getenv('OPENARM_GRASP_TEST') == '1' else 'shelf-auto'
            report('direct_existing_start', authorization=command + ' --start')
        confirmed = player.confirm_supported_start(rest)
        motion_started = True
        player.lease.in_motion = True
        # Active starts check the live camera and measured correction sweep
        # with the local planner before sending any recovery target.
        if vars(node).get('active_control') is not None:
            ok = node.active_control.run(player)
            actual, a = finish_at_rest(node, rest, keep_driver=keep_driver)
            if ok == 'observer_returned':
                report('observer_complete', payload='empty', grasps=0, shelf_releases=0,
                       returned_to_rest=True, max_rest_error_rad=a, positions=actual)
                return
            report('cycle_complete' if ok else 'view_unavailable', payload=payload,
                   grasps=int(ok), package_grasps=int(ok), shelf_releases=int(ok),
                   returned_to_rest=True, max_rest_error_rad=a, positions=actual)
            if not ok:
                raise RuntimeError('No reliable raised wrist view. Returned to support without pickup.')
            return
        player.align_supported_start(rest, confirmed)
        active_packet = 0
        grasped = False
        seat_target = None
        total_grips = releases = 0
        stages = list(stages)
        for stage in stages:
            if stage.packet and stage.packet != active_packet:
                if active_packet and (releases != active_packet or player.grip is not None):
                    raise TrackingLag('previous packet did not complete its measured release')
                if stage.packet > 1 and payload == 'package':
                    player.await_refill(stage.packet)
                active_packet = player.packet = stage.packet
                node.precision_frames = node.packet_frames[active_packet]
                grasped, hold = False, PINCH
            stage_name = stage.name
            node.stage = f'bag{stage.packet}/{stage.name}' if stage.packet else stage.name
            report('stage', name=stage.name, packet=stage.packet)
            if stage.name in ('lift','carry_to_shelf','seat_on_shelf','release_on_shelf'):
                if not grasped or (payload == 'package' and
                        (player.grip is None or player.grip.hold is None)):
                    raise TrackingLag('transport requires a verified pickup')
            if player.grip is not None:
                hold = player.grip.hold
            if stage.name == 'release_on_shelf':
                if seat_target is None or not completed or completed[-1] != 'seat_on_shelf':
                    raise RuntimeError('release requires a settled shelf pose')
                actual, _ = player.monitor()
                if not player.at_pose(actual, 'seat'):
                    actual = player.settled(seat_target, dwell=.30, precision='seat')
                if player.grip is not None and player.grip.lost is not None:
                    player.wait(.26)
                    actual, _ = player.monitor()
                    if player.grip.lost is not None:
                        raise TrackingLag('package contact unconfirmed at shelf')
                player.check_seat(actual)
                player.seat_anchor = seat_target
                player.seated = True
                report('release_at_shelf', packet=stage.packet, tip_xyz=node.tip(actual)[:3, 3].tolist(),
                       pose_error=node.tip_error(actual, 'seat'), payload=payload)
                player.grip = None
            if stage.name == 'grasp':
                if node.mock and payload == 'package':
                    node.fixture_width = .009 if stage.packet else .027  # offline fixture, per finger
                hold = player.close_at_pickup(payload)
                overlap = None
            else:
                targets = [(*q[:-1], hold if q[-1] == PINCH else q[-1]) for q in stage.targets]
                overlap = player.follow(targets)
            target = stage.targets[-1]
            target = (*target[:-1], hold if target[-1] == PINCH else target[-1])
            dwell = {'left_alternate_view': 1.35, 'grasp': 1.20,
                     'seat_on_shelf': 1.20, 'release_on_shelf': 1.00}.get(stage.name, .80)
            precision = {'right_approach': 'pickup', 'seat_on_shelf': 'seat', 'release_on_shelf': 'seat'}.get(stage.name)
            actual = player.settled(target, dwell=dwell, precision=precision)
            if stage.name == 'seat_on_shelf':
                seat_target = target
            expected_width = player.grip.width if player.grip is not None else target[-1]
            if stage.name == 'grasp':
                grasped = True
                total_grips += 1
            if stage.name == 'release_on_shelf':
                if abs(actual[-1] - target[-1]) > FINGER_TOL:
                    raise TrackingLag('架面張爪尚未到位，已保持。')
                report('gripper_open_verified', packet=stage.packet, measured_finger_m=actual[-1],
                       commanded_finger_m=target[-1], seat_error=node.tip_error(actual, 'seat'))
                releases += 1
                player.seated = False
                node.fixture_width = None
            completed.append(stage.name)
            report('reached', name=stage.name, packet=stage.packet, positions=actual, errors=errors(actual, (*target[:-1], expected_width)),
                   stationary_seconds=dwell, min_reference_overlap_s=overlap)
        actual, a = finish_at_rest(node, rest, keep_driver=keep_driver)
        report('cycle_complete', payload=payload, grasps=total_grips, package_grasps=total_grips if payload == 'package' else 0,
               empty_pinches=total_grips if payload == 'empty' else 0, shelf_releases=releases, returned_to_rest=True,
               max_rest_error_rad=a, existing_driver_retained=keep_driver, positions=actual)
    except BaseException as exc:
        lift = getattr(getattr(player, 'active', None), 'lift_guard', None)
        if lift is not None:
            report('observer_stop_latched', reason=str(exc), stage=node.stage,
                   last_brake_pose=player.brake_pose, standstill_verified=False)
        if vars(node).get('hand_guard') is not None and node.hand_guard.failed:
            print(f'【鎖停】{node.stage}　此回合不再自動續走，請維持支撐。', flush=True)
            report('hand_stop_latched', reason=node.hand_guard.failed, stage=node.stage)
        elif not isinstance(exc, OperatorStop) and not keep_driver and not motion_started and not node.mock and not Path(__file__).with_name("released-at-rest").exists():
            try:
                finish_at_rest(node, rest)
            except RuntimeError as release_error:
                report('release_unconfirmed', reason=str(release_error))
        if vars(node).get('active_control') is not None:
            stage_name = node.stage
        report('interrupted', stage=stage_name, completed=completed, last_command=player.command,
               handover='Short segments stopped. Check live drive state and support before releasing.')
        raise
