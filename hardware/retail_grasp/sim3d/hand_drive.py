"""Isaac adapter for the native arm trajectory and finger command topics."""

import numpy as np
from builtin_interfaces.msg import Time
from rosgraph_msgs.msg import Clock
from trajectory_profile import arm_window
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory

from route import CONTROLLER, GRIPPER, JOINTS, LEFT_FINGER


class Drive:
    def __init__(self, ros, folder):
        self.ros = ros
        self.names = [*JOINTS, LEFT_FINGER]
        self.commands = None
        self.sent_ns = 0
        node = ros.node
        self.states = node.create_publisher(JointState, "/robot_joint_states", 1)
        self.arms = {
            s: node.create_publisher(JointTrajectory, f"/{name}/joint_trajectory", 1)
            for s, name in CONTROLLER.items()
        }
        self.fingers = [
            node.create_publisher(Float64MultiArray, f"/{name}/commands", 1)
            for name in (GRIPPER, "left_gripper_controller")
        ]
        node.create_subscription(JointState, "/robot_joint_commands", self.receive, 1)
        self.clock = node.create_publisher(Clock, "/clock", 1)
        self.ns = 1_000_000_000
        self.steps = self.windows = 0
        self.reference = self.previous = self.finger = None
        self.braking = False
        self.stop_ns = 0
        self.dispatch_gap = False
        self.issued = None
        self.disturbance = None

        def ready():
            self.advance()
            return (folder / "controllers.ready").exists() and all(
                p.get_subscription_count()
                for p in [*self.arms.values(), *self.fingers, self.states]
            )

        ros.wait(ready, timeout=45)

    def advance(self):
        self.ns += 10_000_000
        sec, ns = divmod(self.ns, 10**9)
        self.clock.publish(Clock(clock=Time(sec=sec, nanosec=ns)))

    def follow(self, profile, elapsed, check=None):
        self.braking = False
        self.reference = profile, elapsed, check

    def brake(self):
        self.reference = None
        self.braking = True

    def dispatch(self, target):
        if self.braking:
            return
        issued = None
        if self.reference is not None:
            profile, elapsed, check = self.reference
            self.reference = None
            if profile is not getattr(self, "active", None):
                self.active = profile
                self.origin = self.ns - round(elapsed * 1e9)
                self.refresh = 0
            if self.ns < self.refresh:
                return
            points, covered = profile.window(elapsed)
            issued = profile, covered
            # Isaac's shelf planner returns the seven moving axes and aperture.
            # The observer stays at its checked position for the entire window.
            left = target[:7]
            zero = np.zeros(7)
            points = [
                (t, np.r_[left, q], np.r_[zero, v], np.r_[zero, a])
                for t, q, v, a in points
            ]
            origin = self.origin
            self.refresh = self.ns + round(1e8 / profile.window_scale)
        else:
            self.active = None
            check = None
            if self.previous is not None and np.array_equal(
                target[:14], self.previous[:14]
            ):
                return
            # Unprofiled contact and viewpoint steps have no future plan.
            start = self.previous if self.previous is not None else target
            zero = np.zeros(14)
            points = [(0.0, start, zero, zero), (0.01, target, zero, zero)]
            origin = self.ns
        sent = False
        for side, pub in self.arms.items():
            msg = arm_window(points, origin, side)
            if check is not None and not check():
                self.brake()
                if sent:
                    raise RuntimeError("Hand clearance expired during partial JTC dispatch")
                self.dispatch_gap = True
                return
            pub.publish(msg)
            sent = True
        self.stop_ns = origin + round(points[-1][0] * 1e9)
        self.windows += 1
        self.issued = issued

    def receive(self, msg):
        if len(msg.name) != len(self.names) or set(msg.name) != set(self.names):
            raise ValueError("Unexpected controller joint set")
        if msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec <= self.sent_ns:
            return
        values = dict(zip(msg.name, msg.position, strict=True))
        self.commands = np.array([values[n] for n in self.names])

    def exchange(self, q, dq, target):
        self.steps += 1
        # 120 Hz control loop samples a held 100 Hz native controller output.
        if self.steps % 6 == 0:
            return self.commands.copy()
        msg = JointState(name=self.names, position=q.tolist(), velocity=dq.tolist())
        msg.header.stamp = self.ros.node.get_clock().now().to_msg()
        self.states.publish(msg)
        self.dispatch(target)
        if not self.braking and (
            self.finger is None or not np.array_equal(self.finger, target[14:])
        ):
            for pub, pos in zip(self.fingers, target[14:], strict=True):
                pub.publish(Float64MultiArray(data=[float(pos)]))
            self.finger = target[14:].copy()
        self.previous = target.copy()
        self.sent_ns = self.ros.node.get_clock().now().nanoseconds
        self.commands = None
        self.advance()
        self.ros.wait(lambda: self.commands is not None)
        return self.commands.copy()

    def attach(self, trial):
        apply = trial.robot.apply_action
        indices = np.r_[trial.li, trial.ri, trial.grip[0], trial.lgrip[0]].astype(int)

        def feedback(values):
            # The hardware encoder reports half the aperture. The two
            # simulated jaw DOFs can move asymmetrically around the pouch.
            result = values[indices]
            result[14] = values[trial.grip].mean()
            result[15] = values[trial.lgrip].mean()
            return result

        def control(action):
            target = action.joint_positions
            command = self.exchange(
                feedback(trial.robot.get_joint_positions()),
                feedback(trial.robot.get_joint_velocities()),
                target[indices],
            )
            if self.disturbance is not None:
                self.disturbance(command)
            target[indices] = command
            target[trial.grip] = command[14]
            target[trial.lgrip] = command[15]
            apply(action)

        trial.robot.apply_action = control
