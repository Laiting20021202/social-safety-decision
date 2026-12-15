"""Forward only one prechecked MoveIt goal. Keep cancellation alive outside the motion process."""

import hashlib
import json
import os
import signal
import socket
import sys
import time

import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory as Follow
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.signals import SignalHandlerOptions
from rosidl_runtime_py.convert import message_to_ordereddict
from unique_identifier_msgs.msg import UUID

# The flow return previously had at least 135 ms of lookahead. This is a
# supervision deadline, not a bound on JTC cancellation latency or stopping travel.
LEASE = .135


def fingerprint(trajectory):
    # CDR alignment padding can differ across processes.
    data = json.dumps(message_to_ordereddict(trajectory), allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def send(pipe, *args):
    pipe.sendall(json.dumps(args).encode())


class Guard:
    def __init__(self, node, pipe, prefix, target):
        self.pipe = pipe
        self.target = ActionClient(node, Follow, target)
        self.server = ActionServer(node, Follow, prefix + "/checked_right/follow_joint_trajectory",
                                   self.forward, goal_callback=self.accept, cancel_callback=self.cancel)
        self.uid = self.digest = self.handle = None
        self.claimed = self.closed = self.stopping = False
        self.deadline = self.retry_at = 0.

    def notify(self, *event):
        if not self.closed:
            try:
                send(self.pipe, *event)
            except OSError:
                self.closed = True

    def stop(self, reason):
        if not self.stopping:
            self.stopping = True
            self.notify("stop", reason)
        # An accepted cancel request is not a terminal controller result.
        # Retain this exact handle across a lost reply or a late acceptance.
        now = time.monotonic()
        if self.handle is not None and now >= self.retry_at:
            self.retry_at = now + .10
            try:
                self.handle.cancel_goal_async()
            except RuntimeError as exc:
                print(f"JTC cancellation unavailable for {self.uid}: {exc}", flush=True)

    def cancel(self, goal):
        self.stop("MoveIt requested cancellation")
        return CancelResponse.ACCEPT

    def service(self):
        # Read the local lease independently from DDS callbacks. Late pings
        # must never revive a revoked goal, even if the pipe had a backlog.
        if self.uid and time.monotonic() >= self.deadline:
            self.stop("motion supervision expired")
        while not self.closed:
            try:
                data = self.pipe.recv(1024)
            except BlockingIOError:
                break
            except OSError:
                data = b""
            if not data:
                self.closed = True
                break
            op, *values = json.loads(data)
            if op == "arm" and not self.uid and not self.stopping:
                self.uid, self.digest, stamp = values
                self.deadline = stamp + LEASE
                self.notify("armed", self.uid)
            elif op == "tick" and values[0] == self.uid and not self.stopping:
                self.deadline = values[1] + LEASE
            elif op == "stop":
                self.stop("motion canceled")
            elif op == "close":
                self.closed = True
        if self.stopping or self.closed or (self.uid and time.monotonic() >= self.deadline):
            self.stop("motion process disconnected or late")

    def accept(self, goal):
        self.service()
        if self.stopping or self.claimed or not self.uid or goal != Follow.Goal(trajectory=goal.trajectory):
            return GoalResponse.REJECT
        try:
            if fingerprint(goal.trajectory) != self.digest:
                return GoalResponse.REJECT
        except ValueError:
            return GoalResponse.REJECT
        self.claimed = True
        return GoalResponse.ACCEPT

    async def forward(self, outer):
        self.service()
        failure = Follow.Result(error_code=Follow.Result.INVALID_GOAL)
        if self.stopping:
            outer.abort()
            self.claimed = False
            return failure
        uid = self.uid
        future = self.target.send_goal_async(outer.request, goal_uuid=UUID(uuid=list(bytes.fromhex(uid))))
        self.notify("sent", uid)
        handle = await future
        if not handle.accepted:
            self.claimed = False
            self.stop("JTC rejected the goal")
            outer.abort()
            return failure
        self.handle = handle
        self.notify("accepted", uid)
        self.service()
        if self.stopping:
            self.stop("canceled during acceptance")
        response = await handle.get_result_async()
        self.handle = None
        self.notify("result", uid, response.status, response.result.error_code)
        self.uid = self.digest = None
        self.claimed = False
        if outer.is_cancel_requested:
            outer.canceled()
        elif not self.stopping and response.status == GoalStatus.STATUS_SUCCEEDED and response.result.error_code == 0:
            outer.succeed()
        else:
            outer.abort()
        return response.result


def run(fd, prefix, target):
    pipe = socket.socket(fileno=fd)
    pipe.setblocking(False)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("flow_guard", namespace=prefix)
    guard = Guard(node, pipe, prefix, target)
    signal.signal(signal.SIGTERM, lambda *_: setattr(guard, "closed", True))
    signal.signal(signal.SIGINT, lambda *_: setattr(guard, "closed", True))
    ready = False
    try:
        while not guard.closed or guard.claimed:
            guard.service()
            if not ready and guard.target.server_is_ready():
                guard.notify("ready", os.getpid())
                ready = True
            rclpy.spin_once(node, timeout_sec=.005)
    finally:
        guard.stop("guard shutdown")
        guard.server.destroy()
        guard.target.destroy()
        node.destroy_node()
        rclpy.try_shutdown()
        pipe.close()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], sys.argv[3])
