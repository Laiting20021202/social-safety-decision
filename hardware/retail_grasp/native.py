"""ROS 2 control and independent wire readback for the lab OpenArm V10."""
from collections import deque
import json
import math
import os
import time
import threading
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from control_msgs.msg import JointTrajectoryControllerState
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents, SetHardwareComponentState, SwitchController
from builtin_interfaces.msg import Duration
from lifecycle_msgs.msg import State
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_action_status_default, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from can_preflight import classify, read_text, snapshot
from route import ARM, CONTROLLER, FINGER, GRIPPER, JOINTS, LEFT_FINGER, SIDES
from wire import Wire
from route import active_rest_target, joint_limits, supported_arm_command
from startup_feedback import require_supported_feedback
from kinematics import Model, tip_error
from route import SHELF, LEFT_VIEW, RECORDED, APPROACH

BUS = {'left': 'can1', 'right': 'can0'}
LEFT_GRIPPER = 'left_gripper_controller'
GROUP = {'left': (CONTROLLER['left'], LEFT_GRIPPER), 'right': (CONTROLLER['right'], GRIPPER)}
CLAIMS = {CONTROLLER[s]: {n + '/position' for n in ARM[s]} for s in SIDES}
CLAIMS[GRIPPER] = {FINGER + '/position'}
CLAIMS[LEFT_GRIPPER] = {LEFT_FINGER + '/position'}
BROADCAST = 'joint_state_broadcaster'
TYPE = {c: 'joint_trajectory_controller/JointTrajectoryController' for c in CONTROLLER.values()}
TYPE[LEFT_GRIPPER] = 'forward_command_controller/ForwardCommandController'
TYPE.update({GRIPPER: 'forward_command_controller/ForwardCommandController',
             BROADCAST: 'joint_state_broadcaster/JointStateBroadcaster'})
TOPICS = {s: '/' + CONTROLLER[s] + '/joint_trajectory' for s in SIDES}
TOPICS['gripper'] = '/' + GRIPPER + '/commands'
# Keep buffered feedback inside the 80 ms history of an outgoing trajectory window.
MAX_BUFFERED_LEAD_NS = 80_000_000
EMPTY_FEEDBACK_TIMEOUT = .500


def control_topic(node, name):
    return vars(node).get("control_namespace", "/").rstrip("/") + name


def report(event, **detail):
    print(json.dumps({'time': round(time.time(), 3), 'event': event, **detail}, allow_nan=False), flush=True)


class StaleJointFeedback(RuntimeError):
    """The joint-state cache is empty or its source or delivery timestamp is too old."""

    def __init__(self, message, *, age=None):
        super().__init__(message)
        self.age = age


class MissingDirectEndpoint(RuntimeError):
    """A required ROS endpoint is not visible on the workstation yet."""


def matches_previous_right_hold(prior, peer, msg, measured, rest, velocity):
    """Recognize the same controller's stationary endpoint from the preceding run."""
    from tracking import MAX_LEAD
    from trajectory_profile import ARM_SPEED, BRAKE, HORIZON

    if not prior or peer.hex() != prior.get("peer") or list(msg.joint_names) != prior.get("names"):
        return False
    actual, command = prior.get("measured", ()), prior.get("reference", ())
    ref = msg.reference
    axes = (actual, command, ref.positions, ref.velocities)
    if any(len(axis) != 7 or not all(map(math.isfinite, axis)) for axis in axes):
        return False
    if not all(abs(v) <= .001 for v in ref.velocities) or not all(abs(v) <= .03 for v in velocity[:-1]):
        return False
    if any(not (abs(measured[n] - rest[JOINTS.index(n)]) <= .003 and abs(measured[n] - q) <= MAX_LEAD)
           for n, q in zip(msg.joint_names, ref.positions)):
        return False
    # The JTC can settle on the last reference or inside its finite braking window.
    same_command = all(abs(q-r) <= .001 for q, r in zip(ref.positions, command))
    brake_travel = ARM_SPEED * (HORIZON + BRAKE) + .002
    in_brake = all(min(m, r)-.002 <= q <= max(m, r)+.002 and abs(q-m) <= brake_travel
                   for q, m, r in zip(ref.positions, actual, command))
    return same_command or in_brake


def feedback_sample(samples, now_ns, source, *, remote):
    if not samples:
        raise StaleJointFeedback(f'no {source}')

    def stamp_ns(msg):
        return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec

    arrived, msg = samples[-1]
    stamp = stamp_ns(msg)
    if remote and 0 < stamp - now_ns <= MAX_BUFFERED_LEAD_NS:
        # The driver clock can lead the workstation. Use a real, already-due
        # sample without sleeping in the motion loop or rewriting its stamp.
        for arrived, msg in reversed(samples.copy()):
            stamp = stamp_ns(msg)
            if stamp <= now_ns:
                break
        else:
            raise StaleJointFeedback(f'waiting for {source} source time')
    age = (now_ns - stamp) * 1e-9
    if age < -.025:
        raise RuntimeError(f'{source} timestamp is in the future ({age:.3f} s)')
    received_age = time.monotonic() - arrived if arrived is not None else 0.
    if age > .25 or received_age > .25:
        raise StaleJointFeedback(f'stale {source} (source {age:.3f} s, received {received_age:.3f} s)',
                                 age=max(age, received_age))
    return stamp, msg


class BusCheck:
    def __init__(self, mock):
        self.mock = mock
        self.previous = None if mock else snapshot(BUS.values())

    def sample(self, require=(), inventory=False):
        if self.mock:
            return {}
        after = snapshot(BUS.values())
        subscriptions = {}
        if inventory:
            subscriptions = {str(p): read_text(p) for p in Path('/proc/net/can').glob('rcvlist_*')}
            if not subscriptions:
                raise RuntimeError('CAN subscriptions unavailable in control namespace')
        assessment = classify(self.previous, after, subscriptions)
        self.previous = after
        traffic = {}
        issues = []
        for f in assessment['findings']:
            if f['code'] in ('TRAFFIC_OBSERVED', 'NO_RX_EVIDENCE'):
                traffic[f['interface']] = f['evidence']['delta']
            if f['level'] != 'info' and f['code'] != 'NO_RX_EVIDENCE':
                issues.append(f)
        if inventory:
            report('can_preflight', findings=assessment['findings'])
        if issues:
            raise RuntimeError('CAN-FD check: ' + str(issues))
        for side in require:
            delta = traffic.get(BUS[side], {})
            if min(delta.get('rx_packets', 0), delta.get('tx_packets', 0)) <= 0:
                raise RuntimeError(f'{side} {BUS[side]}: missing current CAN request/reply traffic')
        return traffic


def elbow_telemetry(last, stamp):
    """Keep JointState diagnostics separate from controller feedback and commands."""
    if last is None:
        return None
    _, msg = last
    name = 'openarm_right_joint4'
    if msg.name.count(name) != 1:
        return None
    i = msg.name.index(name)
    t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    if abs(t - stamp) > .05:
        return None
    result = {'t': t}
    for key, values in (('position', msg.position), ('velocity', msg.velocity), ('effort', msg.effort)):
        if len(values) == len(msg.name) and math.isfinite(values[i]):
            result[key] = values[i]
    return result


def joint_state_effort(samples, joint_names, controller_stamp_ns):
    """Match measured arm torque to the JTC joint order and source time."""
    closest = None
    best_skew = 25_000_001
    for _, sample in reversed(samples):
        stamp = sample.header.stamp.sec * 10**9 + sample.header.stamp.nanosec
        skew = abs(stamp - controller_stamp_ns)
        if skew < best_skew:
            closest = stamp, sample
            best_skew = skew
        if stamp <= controller_stamp_ns:
            break
    if closest is None:
        return None
    stamp_ns, msg = closest
    if len(msg.effort) != len(msg.name):
        return None
    torque = dict(zip(msg.name, msg.effort))
    if len(torque) != len(msg.name):
        return None
    values = [torque.get(name, float('nan')) for name in joint_names]
    if not any(map(math.isfinite, values)):
        return None
    return {'stamp_ns': stamp_ns, 'nm': [v if math.isfinite(v) else None for v in values]}


class Native(Node):
    def __init__(self, mock, check_driver=None, *, observe=False, ros_only=False, control_namespace="/"):
        from rclpy.validate_namespace import validate_namespace

        validate_namespace(control_namespace)
        super().__init__(f'cod_grasp_inspect_{os.getpid()}' if observe else 'cod_snack_native_trial')
        self.control_namespace = control_namespace
        self.mock = mock
        self.ros_only = ros_only
        self.bus = BusCheck(mock or ros_only)
        self.wire = None if mock or ros_only else Wire()
        self.check_driver = check_driver
        self.controller_states = {c: deque(maxlen=32 if ros_only else 1) for c in CONTROLLER.values()}
        self.tracking_callback = None
        self.stage = 'startup'
        self.startup_pose = None
        self.start_wire_stamps = ()
        self.finger_sample = None
        self.fixture_width = None
        if self.wire is not None and not observe:
            self.measured = self.create_publisher(JointState, '/cod_grasp/encoders', 1)
            self.create_timer(.1, self.publish_encoders)
        self.manager_clients = {}
        self.last = None
        self.recent_joint_states = deque(maxlen=512) if ros_only else None
        self.encoder_sample = None
        self.goals = {}
        self.xml = None
        self.create_subscription(String, control_topic(self, '/robot_description'), self._model,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        for c in CONTROLLER.values():
            if check_driver or ros_only:
                self.create_subscription(JointTrajectoryControllerState, control_topic(self, f'/{c}/controller_state'),
                                         lambda msg, c=c: self._controller_state(c, msg),
                                         qos_profile_sensor_data)
            self.create_subscription(GoalStatusArray, control_topic(self, f'/{c}/follow_joint_trajectory/_action/status'),
                                     lambda msg, c=c: self.goals.update({c: msg}), qos_profile_action_status_default)

        # The motion executor can be busy with inventory, graph reads or logging.
        # Receive the latest measured state on a separate, subscription-only node.
        self.joint_reader_error = None
        self.reader_stop = threading.Event()
        self.reader = Node(self.get_name() + '_joint_reader', context=self.context,
                           use_global_arguments=False, enable_rosout=False, start_parameter_services=False)
        self.reader.create_subscription(JointState, control_topic(self, '/joint_states'), self._joints,
                                        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.reader_executor = SingleThreadedExecutor(context=self.context)
        self.reader_executor.add_node(self.reader)
        self.reader_thread = threading.Thread(target=self._receive_joints, name='joint-feedback', daemon=True)
        self.reader_thread.start()

    def _receive_joints(self):
        try:
            while not self.reader_stop.is_set() and self.context.ok():
                self.reader_executor.spin_once(timeout_sec=.10)
        except ExternalShutdownException:
            pass
        except Exception as error:
            self.joint_reader_error = str(error)

    def destroy_node(self):
        self.reader_stop.set()
        self.reader_executor.wake()
        self.reader_thread.join()
        self.reader_executor.shutdown()
        self.reader.destroy_node()
        super().destroy_node()

    def _controller_state(self, controller, msg):
        self.controller_states[controller].append((time.monotonic() if self.ros_only else None, msg))
        if self.tracking_callback is not None:
            self.tracking_callback("right" if controller == CONTROLLER["right"] else "left", msg)

    def record_tracking(self, stream):
        last = {}
        def record(side, msg):
            stamp_ns = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            stamp = stamp_ns * 1e-9
            if stamp - last.get(side, 0.) < .039:
                return
            last[side] = stamp
            ref, actual = msg.reference, msg.feedback
            row = {'stage': self.stage, 'side': side, 't': stamp, 't_ns': stamp_ns, 'names': list(msg.joint_names),
                   'q_ref': list(ref.positions), 'v_ref': list(ref.velocities), 'a_ref': list(ref.accelerations),
                   'q': list(actual.positions), 'v': list(actual.velocities), 'right_finger': self.finger_sample}
            samples = self.recent_joint_states
            if samples is None:
                samples = (self.last,) if self.last else ()
            else:
                samples = samples.copy()
            row['joint_state_effort'] = joint_state_effort(samples, msg.joint_names, stamp_ns)
            sample = self.encoder_sample
            if sample is not None and abs(sample[0] * 1e-9 - stamp) <= .05:
                group = slice(0, 7) if side == 'left' else slice(7, 14)
                row['encoder'] = {'t_ns': sample[0], 'q': sample[1][group], 'v': sample[2][group]}
            if side == 'right' and self.stage.rsplit('/', 1)[-1] in ('startup', 'supported_rest_recovery', 'taught_start'):
                row['right_elbow_joint_state'] = elbow_telemetry(self.last, stamp)
            stream.write(json.dumps(row, separators=(',',':')) + '\n')
        if self.ros_only:
            # Reuse the JTC feedback subscription on the motion executor.
            self.tracking_callback = record
            return
        for side in SIDES:
            self.create_subscription(JointTrajectoryControllerState, control_topic(self, f'/{CONTROLLER[side]}/controller_state'),
                                     lambda msg, s=side: record(s, msg), qos_profile_sensor_data)

    def _model(self, msg):
        self.xml = msg.data

    def _joints(self, msg):
        self.last = (time.monotonic(), msg)
        if self.recent_joint_states is not None:
            self.recent_joint_states.append(self.last)

    def pump(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=min(.015, max(0., end - time.monotonic())))

    def call(self, kind, service, **values):
        if service not in self.manager_clients:
            self.manager_clients[service] = self.create_client(kind, control_topic(self, '/controller_manager/' + service))
        client = self.manager_clients[service]
        if not client.wait_for_service(timeout_sec=3):
            raise RuntimeError(service + ' unavailable')
        future = client.call_async(kind.Request(**values))
        rclpy.spin_until_future_complete(self, future, timeout_sec=5)
        if not future.done() or future.result() is None:
            raise RuntimeError(service + ' response missing; inspect current state before retry')
        return future.result()

    def owners(self):
        graph = self.get_node_names_and_namespaces()
        if getattr(self, 'ros_only', False) is True and (self.get_name(), '/') not in graph:
            raise MissingDirectEndpoint('waiting for local ROS node /' + self.get_name())
        if (self.check_driver or getattr(self, 'ros_only', False) is True) and graph.count((self.get_name(), '/')) != 1:
            raise RuntimeError('domain 上的取放程式名稱重複或無法確認。')
        namespace = vars(self).get('control_namespace', '/')
        if getattr(self, 'ros_only', False) is not True and graph.count(('controller_manager', namespace)) != 1:
            raise RuntimeError(f'expected exactly one {control_topic(self, "/controller_manager")}')
        for name in (*TOPICS.values(), f'/{LEFT_GRIPPER}/commands'):
            topic = control_topic(self, name)
            others = [p.node_name for p in self.get_publishers_info_by_topic(topic)
                      if (p.node_name, p.node_namespace) != (self.get_name(), '/')]
            if others:
                raise RuntimeError(f'{topic} already has command publishers {others}')
        own = getattr(self, "flow_goal", None)
        for c, msg in self.goals.items():
            for s in msg.status_list:
                if s.status not in (GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING, GoalStatus.STATUS_CANCELING):
                    continue
                if (own is not None and c == CONTROLLER["right"] and bytes(s.goal_info.goal_id.uuid) == own
                        and s.status != GoalStatus.STATUS_CANCELING):
                    continue
                raise RuntimeError('existing trajectory action on ' + c)

    def publish_encoders(self):
        if self.wire is None:
            return
        try:
            raw = self.wire.current()
        except RuntimeError:
            return
        names = (*JOINTS, LEFT_FINGER)
        msg = JointState(name=list(names), position=[raw[n][1] for n in names])
        ns = int(min(r[0] for r in raw.values()) * 1e9)
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ns, 10**9)
        self.measured.publish(msg)

    def inventory(self):
        self.owners()
        ctrl = {c.name: c for c in self.call(ListControllers, 'list_controllers').controller}
        components = {h.name: h for h in self.call(ListHardwareComponents, 'list_hardware_components').component}
        hw = {}
        plugin = 'mock_components/GenericSystem' if self.mock else 'openarm_hardware/OpenArm_v10HW'
        for side in SIDES:
            h = components.get(f'openarm_{side}_hardware_interface')
            if h is None or h.class_type != plugin:
                raise RuntimeError(f'{side}: expected native hardware plugin {plugin}')
            hw[side] = h
        return ctrl, hw

    def evidence(self, stage, require=()):
        self.pump(.35)
        if getattr(self, 'ros_only', False) is True:
            self.ready()
            report('controller_topics_ready', stage=stage)
            return
        traffic = self.bus.sample(require, inventory=True)
        ctrl, hw = self.inventory()
        report('inventory', stage=stage, hardware={s: h.state.label for s, h in hw.items()},
               controllers={n: c.state for n, c in ctrl.items()})
        return ctrl, hw, traffic

    def switch(self, activate=(), deactivate=()):
        self.owners()
        reply = self.call(SwitchController, 'switch_controller', activate_controllers=list(activate),
                          deactivate_controllers=list(deactivate), strictness=SwitchController.Request.STRICT,
                          timeout=Duration(sec=3))
        if not reply.ok:
            raise RuntimeError(f'controller switch rejected: activate={activate} deactivate={deactivate}')

    def _check_supported_sample(self, pose, velocity):
        if max(map(abs, velocity[:-1])) > .12:
            raise RuntimeError('arm moving during startup feedback recovery')
        if self.startup_pose is not None and max(abs(a-b) for a,b in zip(pose[:-1], self.startup_pose[:-1])) > .03:
            raise RuntimeError('arm left the measured support pose during startup feedback recovery')

    def state(self, *, startup_deadline=None, poll=None, require_pair=False):
        try:
            sample = self._read_state()
        except StaleJointFeedback as initial:
            if self.stage != 'startup':
                if vars(self).get('empty_cycle') is not True or initial.age is None:
                    raise
                # Never drive from a stale sample. Only wait out the unused part of
                # the 500 ms empty-cycle deadline, even if delayed frames keep arriving.
                deadline = time.monotonic() + EMPTY_FEEDBACK_TIMEOUT - initial.age
                report('empty_feedback_wait', age_s=initial.age, stage=self.stage)
                while (remaining := deadline - time.monotonic()) > 0:
                    self.pump(min(.005, remaining))
                    if time.monotonic() >= deadline:
                        break
                    try:
                        fresh = self._read_state()
                    except StaleJointFeedback as stale:
                        if stale.age is None:
                            raise
                        if stale.age >= EMPTY_FEEDBACK_TIMEOUT:
                            break
                        deadline = min(deadline, time.monotonic() + EMPTY_FEEDBACK_TIMEOUT - stale.age)
                        continue
                    if time.monotonic() < deadline:
                        report('empty_feedback_recovered', stamp_ns=fresh[0], stage=self.stage)
                        return fresh
                raise StaleJointFeedback(f'500 ms empty-cycle feedback timeout: {initial}') from initial
            report('awaiting_startup_feedback', reason=str(initial))
            previous = wire_before = None
        else:
            if not require_pair:
                return sample
            self._check_supported_sample(sample[1], sample[2])
            previous, wire_before = sample[0], self.start_wire_stamps

        start = time.monotonic()
        # Direct diagnostic and shutdown reads have a short bound. While an
        # operator owns the supported startup hold, use its single shared deadline.
        deadline = start + 1.5 if startup_deadline is None else startup_deadline
        last_progress_log = start
        samples = 0
        while time.monotonic() < deadline:
            if poll is not None:
                poll()
            if self.wire:
                raw = self.wire.current(enabled=True)
                if self.startup_pose is not None:
                    error = max(abs(raw[n][1]-q) for n,q in zip(JOINTS[:-1], self.startup_pose))
                    if error > .03:
                        raise RuntimeError('CAN encoders left the measured support pose during startup')
            self.pump(.02)
            try:
                stamp, pose, velocity = self._read_state()
            except StaleJointFeedback as error:
                previous = wire_before = None
                if time.monotonic() - last_progress_log >= 2.:
                    report('waiting_for_joint_stream', elapsed_s=round(time.monotonic()-start, 2),
                           fresh_samples=samples, reason=str(error))
                    last_progress_log = time.monotonic()
                continue
            self._check_supported_sample(pose, velocity)
            wire_now = self.start_wire_stamps
            if previous is not None:
                if stamp < previous:
                    raise RuntimeError('joint feedback timestamp moved backward')
                max_gap_ns = 250_000_000
                if stamp - previous > max_gap_ns:
                    wire_before = wire_now
                can_advanced = all(new > old for new, old in zip(wire_now, wire_before))
                if 0 < stamp - previous <= max_gap_ns and can_advanced and time.monotonic() < deadline:
                    report('startup_feedback_recovered', waited_s=round(time.monotonic() - start, 3))
                    return stamp, pose, velocity
            if wire_before is None:
                wire_before = wire_now
            if previous != stamp:
                samples += 1
            previous = stamp
        raise StaleJointFeedback('supported startup deadline expired before two fresh advancing joint states')

    def _read_state(self):
        if self.joint_reader_error is not None:
            raise RuntimeError('joint feedback receiver stopped: ' + self.joint_reader_error)
        if self.check_driver:
            self.check_driver()
        remote = getattr(self, 'ros_only', False) is True
        samples = self.recent_joint_states if remote else ((self.last,) if self.last else ())
        stamp, msg = feedback_sample(samples, self.get_clock().now().nanoseconds, 'joint feedback', remote=remote)
        if len(msg.name) != len(set(msg.name)):
            raise RuntimeError('duplicate joint names')
        pos = dict(zip(msg.name, msg.position))
        vel = dict(zip(msg.name, msg.velocity))
        if not all(math.isfinite(pos.get(n, math.nan)) for n in (*JOINTS, LEFT_FINGER)):
            raise RuntimeError('missing/nonfinite position for one of 16 encoders')
        if not all(math.isfinite(vel.get(n, math.nan)) for n in JOINTS):
            raise RuntimeError('missing/nonfinite velocity from driver')
        ros_position = tuple(pos[n] for n in JOINTS)
        if self.wire:
            raw = self.wire.current(enabled=True)
            for n in (*JOINTS, LEFT_FINGER):
                tolerance = .002 if 'finger' in n else .025
                if abs(pos[n] - raw[n][1]) > tolerance:
                    raise RuntimeError(f'{n}: ROS {pos[n]:.4f} disagrees with CAN {raw[n][1]:.4f}')
            if self.stage in ('startup', 'supported_rest_recovery'):
                self.start_wire_stamps = tuple(raw[n][0] for n in (*JOINTS, LEFT_FINGER))
            pos = {n: v[1] for n, v in raw.items()}
            self.finger_sample = raw[FINGER][0], raw[FINGER][1], raw[FINGER][3]
        elif getattr(self, 'ros_only', False) is True:
            effort = dict(zip(msg.name, msg.effort)).get(FINGER, math.nan)
            if not math.isfinite(effort):
                raise RuntimeError('right gripper effort unavailable in /joint_states')
            self.finger_sample = stamp * 1e-9, pos[FINGER], effort
        else:
            # GenericSystem follows position exactly. Only the explicitly selected
            # offline fixture models a compliant stop and shaft effort on the finger.
            width = pos[FINGER]
            torque = 0.
            if self.fixture_width is not None:
                pos[FINGER] = max(width, self.fixture_width)
                torque = (pos[FINGER] - width) * 5. * 1.0472 / .044
            self.finger_sample = stamp * 1e-9, pos[FINGER], torque
        # Keep position and velocity from the same stamped ROS exposure for
        # retiming. Independent CAN positions still drive the hard envelope.
        self.encoder_sample = stamp, ros_position, tuple(vel[n] for n in JOINTS)
        return stamp, tuple(pos[n] for n in JOINTS), self.encoder_sample[2]


    def direct_endpoint(self, endpoints, name, topic):
        if not endpoints:
            raise MissingDirectEndpoint(f'No OpenArm endpoint on {topic} (expected {name}, found 0)')
        if len(endpoints) != 1:
            raise RuntimeError(f'Expected one OpenArm endpoint on {topic}, found {len(endpoints)}')
        endpoint = endpoints[0]
        owner = (endpoint.node_name, endpoint.node_namespace)
        namespace = vars(self).get('control_namespace', '/')
        if owner not in ((name, namespace), ('_NODE_NAME_UNKNOWN_', '_NODE_NAMESPACE_UNKNOWN_')):
            raise RuntimeError(f'Unexpected ROS endpoint {owner} on {topic}')
        # The NUC's participant may be visible before its ROS node names.
        # Require all OpenArm feedback and command endpoints on that peer.
        peer = bytes(endpoint.endpoint_gid)[:12]
        if not any(peer) or peer != getattr(self, 'direct_peer', peer):
            raise RuntimeError(f'OpenArm DDS participant changed on {topic}')
        return peer

    def wait_direct_ready(self):
        # A newly joined Fast DDS participant discovers individual topics at different times.
        deadline = time.monotonic() + 120.
        waiting = None
        while True:
            try:
                self.ready()
                for controller in CONTROLLER.values():
                    topic = control_topic(self, f'/{controller}/controller_state')
                    self.direct_endpoint(self.get_publishers_info_by_topic(topic), controller, topic)
                return
            except MissingDirectEndpoint as missing:
                if str(missing) != waiting:
                    waiting = str(missing)
                    report('awaiting_openarm_endpoint', reason=waiting)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                self.pump(min(.05, remaining))

    def ready(self, held=True):
        if getattr(self, 'ros_only', False) is True:
            self.owners()
            topic = control_topic(self, '/joint_states')
            self.direct_peer = self.direct_endpoint(
                self.get_publishers_info_by_topic(topic), BROADCAST, topic
            )
            endpoints = {TOPICS[side]: name for side, name in CONTROLLER.items()}
            endpoints[TOPICS["gripper"]] = GRIPPER
            for endpoint, name in endpoints.items():
                topic = control_topic(self, endpoint)
                self.direct_endpoint(self.get_subscriptions_info_by_topic(topic), name, topic)
            return
        ctrl, hw = self.inventory()
        if ctrl.get(BROADCAST) is None or ctrl[BROADCAST].state != 'active':
            raise RuntimeError('joint state broadcaster is inactive')
        for side, h in hw.items():
            if h.state.label != 'active':
                raise RuntimeError(f'{side}: hardware is {h.state.label}')
            expected = set()
            for name in GROUP[side]:
                c = ctrl.get(name)
                if c is None or c.type != TYPE[name] or c.state != ('active' if held else 'inactive'):
                    raise RuntimeError(f'{name}: unexpected controller state or type')
                claims = CLAIMS[name] if held else set()
                if set(c.claimed_interfaces) != claims:
                    raise RuntimeError(f'{name}: wrong command interfaces')
                expected.update(claims)
            if {i.name for i in h.command_interfaces if i.is_claimed} != expected:
                raise RuntimeError(f'{side}: competing controller claims')
            if not all(i.is_available for i in h.command_interfaces if i.name in expected):
                raise RuntimeError(f'{side}: unavailable command interface')
        pubs = self.get_publishers_info_by_topic(control_topic(self, '/joint_states'))
        if [(p.node_name, p.node_namespace) for p in pubs] != [(BROADCAST, vars(self).get('control_namespace', '/'))]:
            raise RuntimeError('ambiguous joint state source')

    def prepare(self):
        """Keep the raw supported pose for checks and return the trajectory's initial command."""
        end = time.monotonic() + 22
        while True:
            self.pump(.25)
            try:
                self.ready()
                first, first_pose, first_velocity = self.state()
                first_can = self.start_wire_stamps
                self.pump(.2)
                stamp, pose, velocity = self.state()
                if stamp <= first or self.xml is None:
                    raise RuntimeError('waiting for current joint samples and model')
                if self.wire and (len(first_can) != len(JOINTS) + 1 or len(first_can) != len(self.start_wire_stamps)
                                  or not all(b > a for a, b in zip(first_can, self.start_wire_stamps))):
                    raise RuntimeError('waiting for two advancing CAN samples from every supported joint')
                break
            except RuntimeError:
                if time.monotonic() >= end:
                    raise
        if max(map(abs, (*first_velocity[:-1], *velocity[:-1]))) > .12:
            raise RuntimeError('arm moving at handover')
        self.startup_pose = pose
        self.evidence('native controllers and measured motors ready', SIDES)
        report('feedback_ready', positions=dict(zip(JOINTS, pose)))
        limits = joint_limits(self.xml)
        target = active_rest_target if os.getenv('OPENARM_ROUTE') == 'active' else supported_arm_command
        arms = target(pose[:-1], limits[:-1], previous=first_pose[:-1])
        for name, measured, target in zip(JOINTS[:-1], pose[:-1], arms):
            if target != measured:
                report('rest_target_adjusted', joint=name, measured_rad=measured, target_rad=target)
        return (*arms, pose[-1])

    def existing_hold(self, rest, *, buses=BUS, previous_right_hold=None):
        self.ready()
        model = ElementTree.fromstring(self.xml)
        for side, bus in buses.items():
            hw = model.find(f"./ros2_control[@name='openarm_{side}_hardware_interface']/hardware")
            if (hw is None or hw.findtext('plugin') != 'openarm_hardware/OpenArm_v10HW'
                    or hw.findtext("param[@name='can_interface']") != bus):
                raise RuntimeError(f'{side}: running robot description does not match {bus}')
        # Observe two successive holds, including a new reference from each JTC.
        last_stamp = {}
        for _ in range(2):
            self.pump(.20)
            self.owners()
            _, pose, velocity = self.state()
            if self.wire is not None:
                require_supported_feedback(self.wire.current(enabled=True), enabled=True)
            if max(abs(q - r) for q, r in zip(pose[:-1], rest[:-1])) > .03 or max(map(abs, velocity[:-1])) > .12:
                raise RuntimeError('雙臂仍在移動或已偏離當次支撐起點。')
            for side, controller in CONTROLLER.items():
                topic = control_topic(self, f'/{controller}/controller_state')
                endpoints = self.get_publishers_info_by_topic(topic)
                if getattr(self, 'ros_only', False) is True:
                    self.direct_endpoint(endpoints, controller, topic)
                elif [(p.node_name, p.node_namespace) for p in endpoints] != [(controller, vars(self).get('control_namespace', '/'))]:
                    raise RuntimeError('無法確認軌跡參考位置來源 ' + controller)
                stamp, msg = feedback_sample(self.controller_states[controller], self.get_clock().now().nanoseconds,
                                             controller + ' feedback', remote=getattr(self, 'ros_only', False) is True)
                if set(msg.joint_names) != set(ARM[side]) or len(msg.joint_names) != 7:
                    raise RuntimeError('缺少原生控制器的七軸參考位置 ' + controller)
                if stamp <= last_stamp.get(controller, 0):
                    raise RuntimeError('控制器參考位置未更新 ' + controller)
                last_stamp[controller] = stamp
                ref = msg.reference
                measured = dict(zip(JOINTS, pose))
                known_right = (side == 'right' and previous_right_hold is not None
                               and matches_previous_right_hold(previous_right_hold, self.direct_peer,
                                                               msg, measured, rest, velocity))
                if (len(ref.positions) != 7 or len(ref.velocities) != 7
                        or not (known_right or all(abs(q - measured[n]) <= .055 for n, q in zip(msg.joint_names, ref.positions)))
                        or not all(abs(v) <= .12 for v in ref.velocities)):
                    raise RuntimeError('原生軌跡控制器仍在追蹤其他目標 ' + controller)
                if known_right:
                    self.previous_right_reference = dict(zip(msg.joint_names, ref.positions))

    def power_down_at_rest(self):
        self.ready()
        self.switch(deactivate=[name for group in GROUP.values() for name in group])
        self.evidence('trajectory and gripper controllers stopped')
        self.ready(False)
        released = {}
        for side in SIDES:
            since = time.time()
            component = f'openarm_{side}_hardware_interface'
            reply = self.call(SetHardwareComponentState, 'set_hardware_component_state', name=component,
                              target_state=State(id=State.PRIMARY_STATE_INACTIVE, label='inactive'))
            if not reply.ok or reply.state.label != 'inactive':
                raise RuntimeError('motor release failed: ' + component)
            if self.wire:
                names = (*ARM[side], LEFT_FINGER if side == 'left' else FINGER)
                acknowledged = self.wire.disabled_after(names, since)
                released.update(acknowledged)
                report('motor_disable_acknowledged', side=side, positions=acknowledged)
            self.evidence('released ' + side)
        self.pump(.35)
        if self.wire:
            return tuple(released[n] for n in JOINTS)
        return self.state()[1]
    def validate_route(self, stages, taught=None):
        if not self.xml:
            raise RuntimeError('native robot description unavailable')
        self.limits = joint_limits(self.xml)
        for stage in stages:
            if not stage.targets:
                raise RuntimeError(f'{stage.name}: empty trajectory stage')
            for p in stage.targets:
                if len(p) != len(JOINTS):
                    raise RuntimeError(f'{stage.name}: incomplete native joint target')
                for name, value, (lo, hi) in zip(JOINTS, p, self.limits):
                    if not math.isfinite(value) or not lo <= value <= hi:
                        raise RuntimeError(f'{stage.name}: {name} target {value} outside [{lo}, {hi}]')
        self.model = Model(self.xml)
        self.precision_frames = {}
        self.packet_frames = {}
        self.feed_frames = {}
        if taught is not None:
            for index, packet in enumerate(taught['packets'], 1):
                self.packet_frames[index] = {}
                for label, name in [('pickup', 'right_approach'), ('seat', 'seat_on_shelf')]:
                    stage = next(st for st in stages if st.packet == index and st.name == name)
                    joints = dict(zip(JOINTS, stage.targets[-1]))
                    joints[LEFT_FINGER] = 0.
                    frames = self.model.frames(joints)
                    base = frames[taught['frame']]
                    self.feed_frames[index] = (base @ np.r_[packet['feed_center_m'], 1.0])[:3]
                    reference = base @ np.asarray(packet['precision'][label])
                    dist, angle = tip_error(frames[SHELF['tip_link']], reference)
                    if dist > .001 or angle > .01:
                        raise RuntimeError(f'packet {index} {label}: native URDF disagrees with registered TCP by {dist:.4f} m, {angle:.3f} rad')
                    self.packet_frames[index][label] = reference
            return
        for label, q in [('pickup',APPROACH[-1]), ('seat',RECORDED['place'][-1])]:
            frame = self.tip(LEFT_VIEW + q + (0.,))
            separation = math.dist(frame[:3, 3], SHELF['tip_xyz'][label])
            if separation > .001:
                raise RuntimeError(f'native fingertip differs from recorded {label} by {separation:.4f} m')
            self.precision_frames[label] = frame

    def tip(self, positions):
        joints = dict(zip(JOINTS, positions))
        joints[LEFT_FINGER] = 0.  # independent of the right fingertip frame
        return self.model.frames(joints)[SHELF['tip_link']]

    def tip_error(self, positions, target):
        return tip_error(self.tip(positions), self.precision_frames[target])
