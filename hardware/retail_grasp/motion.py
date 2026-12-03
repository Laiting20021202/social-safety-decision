"""Replay synchronized smooth curves on the native JTCs with bounded stopping distance."""
from math import degrees
import os
import secrets
import select
import time
from pathlib import Path

from builtin_interfaces.msg import Duration, Time
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from native import TOPICS, report
from route import REST_ENCODER_BAND, REST_LIMIT_MARGIN, supported_arm_command
from trajectory_profile import Profile, ARM_SPEED, FINGER_SPEED, BRAKE, HORIZON, taught_arm_rate
from tracking import TrackingProgress, ARM_TOL, MAX_LEAD, PAUSE_LEAD, TRIM_STEP, EndpointCorrection
from grip import Grip, GripContactLost, LOAD_BAND, MAX_WIDTH, TAKEUP_BUDGET, PRELOAD, FIRM_LEAD, MAX_CLOSING_SHAFT, CLOSE_SPEED
from kinematics import ToolCorrection
from route import PINCH
from route import ARM, CONTROLLER, GRIPPER, SIDES

PERIOD = .10          # seconds between overlapping arm messages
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
        self.in_motion = False
        self.lamp = self.refill = self.resume = None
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
                    if self.in_motion and key == b'RED':
                        raise RuntimeError('operator requested a hold')
                elif key.startswith(b'RESUME-'):
                    self.resume = key
                elif key in (b'NEXT2', b'NEXT3'):
                    self.refill = key
            self.last = time.monotonic()
        if time.monotonic() - self.last > 1.8:
            raise RuntimeError('operator heartbeat lost; stopping at last short target')


class Player:
    scene_resumes = 0

    def __init__(self, node, rest):
        self.node = node
        self.command = rest
        self.grip = None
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

    def feedback(self, *, observe=True):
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
        for name, q, (lo, hi) in zip((*ARM['left'], *ARM['right']), actual, self.node.limits):
            if q < lo - .015 or q > hi + .015:
                raise RuntimeError(f'{name} encoder outside the URDF range: {q:.4f} rad')
        a, g = errors(actual, self.command)
        if g > .007:
            raise RuntimeError(f'tracking fault: arm={a:.4f}rad finger={g:.4f}m')
        if observe and getattr(self.node,'scene_protected',False) is True:
            if (not self.node.scene_guard.clear() or self.node.scene_guard.generation != self.scene_generation
                    or self.node.count_publishers(self.node.scene_topic) != 1
                    or not self.sees_previous(actual)):
                return self.wait_scene()
        return actual, velocity

    def sees_previous(self,actual):
        visual=getattr(self.node,'visual',None) if getattr(self.node,'scene_protected',False) is True else None
        if visual is None or self.node.stage.split('/')[-1] not in (
                'carry_to_shelf','seat_on_shelf','release_on_shelf','withdraw_from_shelf','face_shelf','return_wrist'):
            return True
        return visual.prior_clear(visual.tip(actual),time.time_ns())

    def wait_scene(self):
        guard = self.node.scene_guard
        report('scene_hold', stage=self.node.stage, stamp_ns=guard.stamp)
        stationary = None
        while True:
            actual, velocity = self.feedback(observe=False)
            now = time.monotonic()
            if (max(map(abs,velocity[:-1])) > .045 or not guard.clear() or
                    self.node.count_publishers(self.node.scene_topic) != 1 or not self.sees_previous(actual)):
                stationary = None
            elif stationary is None:
                stationary = now
            elif now-stationary >= .30:
                self.command = (*actual[:-1], self.command[-1])
                self.brake_pose = tuple(actual[:-1])
                self.scene_generation = guard.generation
                self.scene_resumes += 1
                report('scene_clear_stationary', stage=self.node.stage)
                return actual,velocity
            self.node.pump(.025)

    def monitor(self):
        actual, velocity = self.feedback()
        if self.grip is not None and self.grip.hold is not None:
            sample = self.node.finger_sample
            phase = self.node.stage.rsplit('/', 1)[-1]
            regulating = self.grip.load_target is not None and phase in ('grasp', 'lift', 'carry_to_shelf')
            floor = max(PINCH, self.pickup_hold - TAKEUP_BUDGET) if regulating else None
            adjusting = self.grip.adjusting_since is not None
            try:
                command = self.grip.check(sample, takeup_floor=floor)
            except GripContactLost as error:
                if not self.taught or not self.packet:
                    raise
                self.recover_package(str(error))
                return self.feedback()
            if command is not None:
                self.finger.publish(Float64MultiArray(data=[command]))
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
        self.brake_pose = tuple(points[-1][1][:-1])
        return end

    def trimmed(self, target):
        if self.grip is not None and self.grip.hold is not None:
            target = (*target[:-1], self.grip.hold)
        return tuple(min(hi, max(lo, q + correction))
                     for q, correction, (lo, hi) in zip(target, self.trim, self.node.limits))

    def read_stationary_seal(self, read):
        from pouch_pose import ObservationPending
        anchor, _ = self.monitor()
        next_notice = time.monotonic()+2.
        while True:
            actual, velocity = self.monitor()
            if max(abs(a-b) for a,b in zip(anchor[:-1],actual[:-1])) > .065:
                raise TrackingLag('等待袋面量測時手臂超出靜止位置，維持夾持')
            if max(map(abs,velocity[:-1])) <= .045:
                try:
                    return read(self.node.base_from_world @ self.node.tip(actual), time.time_ns())
                except ObservationPending as exc:
                    if time.monotonic() >= next_notice:
                        event = 'waiting_for_shelf_vision' if getattr(self.node,'visual',None) else 'waiting_for_visible_seal'
                        report(event, stage=self.node.stage, reason=str(exc))
                        next_notice = time.monotonic()+5.
            self.node.pump(.04)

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

    def follow(self, targets, speed=ARM_SPEED, finger_speed=FINGER_SPEED, *, correcting=False):
        remaining = list(targets)
        smallest_overlap = None
        continuation = []
        detour_check = None
        nominal_rate = 1.
        if self.taught and not correcting and speed == ARM_SPEED:
            phase = self.node.stage.rsplit('/', 1)[-1]
            nominal_rate = taught_arm_rate(phase)
            if getattr(self.node,'scene_protected',False) is True:
                from taught import adaptive_stage_rate
                nominal_rate = adaptive_stage_rate(phase, self.packet, self.grip is not None, self.node.free_turns)
                if phase == 'carry_to_shelf' and self.grip is not None:
                    nominal_rate *= self.loaded_scale
        blend = getattr(self.node,'scene_protected',False) is True and not correcting and nominal_rate > 4.5
        slowdowns = 0
        missed_windows = 0
        while remaining:
            arm_rate = max(1., nominal_rate * .75**slowdowns)
            velocity_limit = min(speed, .025) if slowdowns and arm_rate == 1. else speed
            path = Profile(self.command, [self.trimmed(q) for q in remaining], velocity_limit, finger_speed,
                           rate=4. if self.node.mock else 1., arm_rate=arm_rate, **({'blend':True} if blend else {}))
            visual=getattr(self.node,'visual',None) if getattr(self.node,'scene_protected',False) is True else None
            phase=self.node.stage.rsplit('/',1)[-1]
            if visual is not None and ((phase=='carry_to_shelf' and visual.feedback.auto_session) or phase in ('seat_on_shelf','release_on_shelf','withdraw_from_shelf','face_shelf','return_wrist')
                                       and (visual.grip is not None or visual.stock)):
                if not visual.clearance(path,self,allow_facing_contact=visual.pressing is not None):
                    raise TrackingLag('視覺修正的實際軌跡未通過全臂、持袋或貨架間隙檢查，已保持')
            if detour_check is not None and not detour_check(path):
                raise TrackingLag('修正後的繞路曲線已離開允許區域，維持停留')
            origin = self.node.get_clock().now().nanoseconds
            next_send = next_progress = 0.
            covered = None
            response = TrackingProgress()
            recovery = self.grip_recoveries
            scene_epoch = self.scene_resumes
            while True:
                actual, _ = self.monitor()
                elapsed = (self.node.get_clock().now().nanoseconds - origin)*1e-9
                if elapsed < 0.:
                    raise RuntimeError('ROS clock moved backward')
                if self.scene_resumes != scene_epoch:
                    through = covered if covered is not None else 0.
                    remaining = [q for knot,q in zip(path.knots[1:],remaining) if knot>through+1e-8]
                    guard = self.node.scene_guard
                    if remaining and self.node.stage.endswith('/carry_to_shelf') and guard.unlocated_hand:
                        raise TrackingLag('固定左側看到人手但沒有已登錄的三維位置，帶袋繞路保持停留')
                    if remaining and guard.bounds is not None and self.node.stage.endswith('/carry_to_shelf') and not correcting:
                        from scene_guard import detour
                        geometry = self.node.transfer_clearance
                        epoch = guard.generation
                        bounds = guard.bounds.copy()
                        next_poll = 0.
                        def live():
                            nonlocal next_poll
                            if time.monotonic() >= next_poll:
                                self.node.pump(.002)
                                self.feedback(observe=False)
                                next_poll = time.monotonic()+.04
                                if not guard.clear() or guard.generation != epoch:
                                    raise TrackingLag('繞路核對時視野改變，已停留')
                        def build(start,points):
                            return Profile(start,points,speed,finger_speed,arm_rate=arm_rate,blend=blend)
                        def verified(proposal):
                            live()
                            return geometry.verified(proposal,self.packet,bounds,live)
                        # Rejoin the demonstrated path in free transfer, retaining any later seating knots.
                        n = min(9,len(remaining))
                        physical = [self.trimmed(q) for q in remaining[:n]]
                        def checked_tip(q):
                            live()
                            return self.node.base_from_world @ self.node.tip(q)
                        revised = detour(self.command,physical,checked_tip,self.node.limits,verified,build)
                        if revised is None:
                            raise TrackingLag('帶袋繞路未通過全臂、貨架及包裝間隙檢查，維持停留')
                        continuation = remaining[n:] + continuation
                        remaining = [tuple(v-d for v,d in zip(q,self.trim)) for q in revised]
                        detour_check = verified
                        report('carry_detour_verified',packet=self.packet,knots=len(revised))
                    guard.bounds = None
                    guard.unlocated_hand = False
                    break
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
                if self.grip is not None:
                    reference = (*reference[:-1], self.grip.hold)
                if self.seated and not correcting and not self.at_pose(actual, 'seat'):
                    # Freeze opening at the last published width while the arm
                    # re-establishes the registered support pose.
                    frozen = (*self.seat_anchor[:-1], self.command[-1])
                    report('shelf_pose_catch_up', packet=self.packet, finger_m=frozen[-1])
                    self.settled(frozen, dwell=.30, precision='seat', hold_width=True)
                    break
                desired = tuple(q - bias for q, bias in zip(reference, self.trim))
                lag, _ = errors(actual, desired)
                lead, _ = errors(actual, reference)
                if covered is None and lead > MAX_LEAD:
                    report('waiting_for_encoder_response', stage=self.node.stage, max_error_rad=lead)
                    self.wait_for_response()
                    slowdowns += 1
                    break
                expired = covered is not None and covered < path.duration and elapsed >= covered
                if self.taught and not correcting:
                    lagging = response.lagging(time.monotonic(), actual[:-1], desired[:-1])
                else:
                    lagging = not correcting and lag > PAUSE_LEAD
                if covered is not None and (expired or (t < path.duration and (lead > MAX_LEAD or lagging))):
                    # Both JTCs already have the same finite braking tail. Let it
                    # finish before starting a new spline with zero derivatives.
                    finish = path.duration if covered == path.duration else covered + path.brake
                    self.command = (*self.brake_pose, self.command[-1])
                    self.wait(max(0., finish - elapsed))
                    if detour_check is not None:
                        raise TrackingLag('繞路追蹤或時序偏差，維持制動終點')
                    if expired:
                        missed_windows += 1
                        if missed_windows >= 3:
                            raise TrackingLag(f'{self.node.stage}: three successive command windows expired; holding')
                    waypoint = tuple(q - d for q, d in zip(self.command[:-1], self.trim)) + (self.command[-1],)
                    report('tracking_catch_up', stage=self.node.stage, max_error_rad=lag, arm_rate=arm_rate,
                           reason='window_elapsed' if expired else 'joint_tracking')
                    if correcting:
                        self.wait_for_response()
                    else:
                        self.settled(waypoint, dwell=.25)
                    # The braking tail replaced the taught curve beyond covered.
                    remaining = [q for knot, q in zip(path.knots[1:], remaining) if knot > covered + 1e-8]
                    slowdowns += 1
                    break
                if not self.node.mock and elapsed >= next_progress:
                    print(f'{self.node.stage}  {t:.0f}/{path.duration:.0f} 秒  '
                          f'左肘 {degrees(actual[3]):.1f}°／右肘 {degrees(actual[10]):.1f}°  '
                          f'最大關節偏差 {degrees(lag):.1f}°', flush=True)
                    next_progress = elapsed + 10.
                if elapsed >= next_send and t < path.duration:
                    if covered is not None and covered < path.duration:
                        overlap = covered - elapsed
                        missed_windows = 0
                        smallest_overlap = overlap if smallest_overlap is None else min(smallest_overlap, overlap)
                    covered = self.send_window(path, t, origin)
                    next_send = elapsed + PERIOD / path.window_scale
                if self.finger_command is None or abs(reference[-1] - self.finger_command) > .000008:
                    self.finger.publish(Float64MultiArray(data=[reference[-1]]))
                    self.finger_command = reference[-1]
                self.command = reference
                if t >= path.duration:
                    if continuation:
                        remaining, continuation = continuation, []
                        detour_check = None
                        break
                    return smallest_overlap
                self.node.pump(.018)
        return smallest_overlap

    def settled(self, target, dwell=.80, precision=None, *, hold_width=False):
        correction = EndpointCorrection()
        tool_correction = ToolCorrection()
        started = last_progress = time.monotonic()
        next_trim = started + .65
        since = first = quiet_since = None
        best = float('inf')
        recovery = (self.grip_recoveries,self.scene_resumes)
        while True:
            actual, velocity = self.monitor()
            now = time.monotonic()
            if recovery != (self.grip_recoveries,self.scene_resumes):
                recovery = (self.grip_recoveries,self.scene_resumes)
                started = last_progress = now
                since = first = quiet_since = None
                best = float('inf')
            arm, finger = errors(actual, target)
            stable = max(map(abs, velocity[:-1])) <= .075
            if self.grip is not None and self.grip.hold is not None:
                finger = abs(actual[-1] - self.grip.width)
            finger_ready = finger <= FINGER_TOL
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
            if stable and arm <= ARM_TOL and finger_ready and pose_ok:
                if first is None or errors(actual, first)[0] > .007 or errors(actual, first)[1] > .00065:
                    since, first = now, actual
                if now - since >= dwell:
                    return actual
            else:
                since = first = None
            score = max(arm / ARM_TOL, 0. if finger_ready else finger / FINGER_TOL)
            if precision:
                distance, angle = self.node.tip_error(actual, precision)
                xyz_tol, ang_tol = (.004, .03491) if precision == 'seat' else (.007, .05236)
                score = max(score, distance / xyz_tol, angle / ang_tol)
            if score < best - .06:
                best, last_progress = score, now
            if now - last_progress > 9. or now - started > 55.:
                detail = f' TCP={distance*1000:.2f}mm/{degrees(angle):.2f}deg' if precision else ''
                raise TrackingLag(f'{self.node.stage}: tracking did not converge; arm={arm:.4f}rad finger={finger:.4f}m{detail}')
            if not stable or (arm <= ARM_TOL and pose_ok):
                quiet_since = None
            elif quiet_since is None:
                quiet_since = now
            elif now >= next_trim and now - quiet_since >= .45:
                if precision and not pose_ok and arm <= ARM_TOL:
                    offsets = tool_correction.step(self.node.tip, self.node.precision_frames[precision],
                                 target, actual, self.trim, self.node.limits, ARM_TOL, TRIM_STEP, MAX_LEAD)
                else:
                    offsets = correction.step(target, actual, self.trim, self.node.limits, bool(precision))
                if offsets != self.trim:
                    self.trim = offsets
                    self.follow([target], .014, FINGER_SPEED, correcting=True)
                    report('endpoint_trim', stage=self.node.stage, offsets=self.trim[:-1], error_before_rad=arm,
                           tcp_error_before_mm=round(distance*1000, 2) if precision else None,
                           tcp_error_before_deg=round(degrees(angle), 2) if precision else None)
                next_trim = time.monotonic() + .65
                quiet_since = None
            self.node.pump(.025)

    def at_pose(self, actual, target):
        distance, angle = self.node.tip_error(actual, target)
        if target == 'seat':
            return distance <= .004 and angle <= .03491
        return distance <= .007 and angle <= .05236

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
        end = time.monotonic() + .4
        while time.monotonic() < end:
            self.monitor()
            stamp, _, torque = self.node.finger_sample
            baseline[stamp] = torque
            self.node.pump(.022)
        if len(baseline) < 3:
            raise RuntimeError('not enough independent open-gripper effort samples')
        firm = payload == 'package' and bool(self.packet)
        opening = self.node.finger_sample[1]
        contact = Grip(baseline.values(), min_width=.0045 if self.packet else .008,
                       closing_from=opening if firm else None)
        start = self.command
        path = Profile(start, [(*start[:-1], PINCH)], finger_speed=CLOSE_SPEED,
                       rate=2. if self.node.mock else 1.)
        began = last = time.monotonic()
        scene_epoch = self.scene_resumes
        closure_rate = CLOSE_SPEED * (2. if self.node.mock else 1.)
        while time.monotonic() - began < path.duration + 3.:
            actual, _ = self.monitor()
            sample = self.node.finger_sample
            previous = self.command[-1]
            now = time.monotonic()
            if self.scene_resumes != scene_epoch:
                began += now-last
                scene_epoch = self.scene_resumes
                last = now
            step = closure_rate * min(.08, max(0., now - last))
            last = now
            if contact.acquire(sample, previous):
                if payload == 'empty':
                    raise TrackingLag(f'空夾在單指 {sample[1]*1000:.2f} mm 處遇到持續阻力，已保持。'
                                      '請核對爪間物品與桌面。取用實物時選 --payload package。')
                self.grip = contact
                self.pickup_hold = contact.hold
                report('package_contact', packet=self.packet, width_m=contact.width, hold_m=contact.hold,
                       shaft_nm=sample[2], open_baseline_nm=contact.baseline, opening_m=opening)
                return contact.hold
            # Hold the issued width while confirming contact. If load disappears,
            # resume closing without sending more than PRELOAD ahead of the encoder.
            if contact.since is None and (not firm or sample[2] < MAX_CLOSING_SHAFT):
                nominal = path.sample(now - began)[0][-1]
                lead = FIRM_LEAD if firm else PRELOAD
                width = max(PINCH, min(previous, max(nominal, actual[-1] - lead, previous - step)))
                self.finger.publish(Float64MultiArray(data=[width]))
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
        confirmed = player.confirm_supported_start(rest)
        motion_started = True
        player.lease.in_motion = True
        player.align_supported_start(rest, confirmed)
        active_packet = 0
        grasped = False
        total_grips = releases = 0
        stages = list(stages)
        visual=getattr(node,'visual',None) if getattr(node,'scene_protected',False) is True else None
        for stage_idx, stage in enumerate(stages):
            if stage.packet and stage.packet != active_packet:
                if active_packet and (releases != active_packet or player.grip is not None):
                    raise TrackingLag('previous packet did not complete its measured release')
                if stage.packet > 1 and payload == 'package':
                    player.await_refill(stage.packet)
                active_packet = player.packet = stage.packet
                if visual is not None:
                    visual.number=stage.packet
                    visual.grip=visual.held_size=visual.opened=visual.wanted=None
                    node.transfer_clearance.observed_grip=None
                node.precision_frames = node.packet_frames[active_packet]
                grasped, hold = False, PINCH
            if visual is not None and stage.name in ('lower_open_fingers','seat_lower_seam','release_lower_seam',
                                                    'level_with_facing','square_the_facing','clear_shelf'):
                continue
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
                if not completed or completed[-1] != 'seat_on_shelf':
                    raise RuntimeError('release requires a settled shelf pose')
                actual, _ = player.monitor()
                if not player.at_pose(actual, 'seat'):
                    actual = player.settled(seat_target, dwell=.30, precision='seat')
                if player.grip is not None and player.grip.lost is not None:
                    player.wait(.26)
                    actual, _ = player.monitor()
                    if player.grip.lost is not None:
                        raise TrackingLag('package contact unconfirmed at shelf')
                if visual is not None:
                    visual.verify_release(player)
                    actual,_=player.monitor()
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
                if visual is None and getattr(node,'scene_protected',False) is True and payload == 'package':
                    from pouch_pose import adjust_stages
                    route = node.measured_route
                    def read_pickup(pose,stamp):
                        return (node.scene_guard.grasp_shift(route,stage.packet,pose[:3,3],stamp),
                                node.scene_guard.seal_in_gripper(pose,stamp))
                    delta, player.pickup_seal = player.read_stationary_seal(read_pickup)
                    player.loaded_scale = 1.
                    end = next((j for j in range(stage_idx,len(stages)) if stages[j].packet != stage.packet),len(stages))
                    next_poll = 0.
                    def live_tip(q):
                        nonlocal next_poll
                        if time.monotonic() >= next_poll:
                            node.pump(.002)
                            player.monitor()
                            next_poll = time.monotonic()+.08
                        return node.tip(q)
                    delta_world = node.base_from_world[:3, :3].T @ delta
                    stages[stage_idx:end] = adjust_stages(stages[stage_idx:end],delta_world,live_tip,node.limits)
                    new_seat = next(st for st in stages[stage_idx:end] if st.name=='seat_on_shelf')
                    node.precision_frames['seat'] = node.tip(new_seat.targets[-1])
                    report('measured_seat_shift',packet=stage.packet,delta_m=delta.tolist())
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
            if visual is not None:
                if stage.name=='lift' and visual.feedback.auto_session:
                    visual.register_lift(player)
                if stage.name=='carry_to_shelf':
                    end=next((j for j in range(stage_idx+1,len(stages)) if stages[j].packet!=stage.packet),len(stages))
                    stages[stage_idx+1:end]=visual.prepare(player,stages[stage_idx+1:end])
                if stage.name=='withdraw_from_shelf':
                    visual.inspect(player)
                if stage.name=='face_shelf':
                    visual.face(player)
                if stage.name=='return_wrist':
                    visual.inspect(player)
            if visual is None and stage.name == 'lift' and getattr(node,'scene_protected',False) is True and payload == 'package':
                from pouch_pose import lift_slip
                raised_seal = player.read_stationary_seal(
                    lambda pose, stamp: node.scene_guard.seal_in_gripper(pose,stamp,raised=True))
                angle, radial, player.loaded_scale = lift_slip(player.pickup_seal,raised_seal)
                report('observed_lift_slip',packet=stage.packet,seal_angle_deg=angle,
                       radial_change_m=radial,carry_speed_scale=player.loaded_scale)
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
        if not isinstance(exc, OperatorStop) and not keep_driver and not motion_started and not node.mock and not Path(__file__).with_name("released-at-rest").exists():
            try:
                finish_at_rest(node, rest)
            except RuntimeError as release_error:
                report('release_unconfirmed', reason=str(release_error))
        report('interrupted', stage=stage_name, completed=completed, last_command=player.command,
               handover='Short segments stopped. Check live drive state and support before releasing.')
        raise
