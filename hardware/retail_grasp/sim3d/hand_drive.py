"""Isaac adapter for the native arm trajectory and finger command topics."""

import numpy as np
from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from route import ARM, CONTROLLER, GRIPPER, JOINTS, LEFT_FINGER


class Drive:
    def __init__(self, ros):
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
        ros.wait(
            lambda: all(
                p.get_subscription_count()
                for p in [*self.arms.values(), *self.fingers, self.states]
            )
        )
        self.steps = 0

    def receive(self, msg):
        if len(msg.name) != len(self.names) or set(msg.name) != set(self.names):
            raise ValueError("Unexpected controller joint set")
        if msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec <= self.sent_ns:
            return
        values = dict(zip(msg.name, msg.position, strict=True))
        self.commands = np.array([values[n] for n in self.names])

    def exchange(self, q, dq, target):
        msg = JointState(name=self.names, position=q.tolist(), velocity=dq.tolist())
        msg.header.stamp = self.ros.node.get_clock().now().to_msg()
        self.states.publish(msg)
        for side, off in (("left", 0), ("right", 7)):
            point = JointTrajectoryPoint(
                positions=target[off : off + 7].tolist(),
                time_from_start=Duration(nanosec=2_000_000),
            )
            self.arms[side].publish(
                JointTrajectory(joint_names=list(ARM[side]), points=[point])
            )
        for pub, pos in zip(self.fingers, target[14:], strict=True):
            pub.publish(Float64MultiArray(data=[float(pos)]))
        self.sent_ns = self.ros.node.get_clock().now().nanoseconds
        self.commands = None
        self.ros.wait(
            lambda: (
                self.commands is not None and np.max(abs(self.commands - target)) < 1e-8
            )
        )
        self.steps += 1
        return self.commands

    def attach(self, trial):
        apply = trial.robot.apply_action
        indices = np.r_[trial.li, trial.ri, trial.grip[0], trial.lgrip[0]].astype(int)

        def control(action):
            target = action.joint_positions
            command = self.exchange(
                trial.robot.get_joint_positions()[indices],
                trial.robot.get_joint_velocities()[indices],
                target[indices],
            )
            target[indices] = command
            target[trial.grip] = command[14]
            target[trial.lgrip] = command[15]
            apply(action)

        trial.robot.apply_action = control
