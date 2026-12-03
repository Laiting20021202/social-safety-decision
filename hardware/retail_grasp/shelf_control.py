"""Bounded camera corrections to the taught shelf stroke, using measured fingertip and bag poses."""

from dataclasses import replace
import time

import numpy as np
from scipy.spatial.transform import Rotation

from pouch_pose import ObservationPending, shifted_joints
from shelf_feedback import angle, distance, tilt


def nominal_grasp(packet):
    pouch = np.eye(4)
    pouch[:3, 3] = packet["feed_center_m"]
    pouch[:3, :3] = packet["feed_rotation"]
    return np.linalg.solve(packet["precision"]["pickup"], pouch)


def backing(previous, fixture):
    if not previous:
        return np.array([1.0, 0.0, 0.0]), fixture["board_x_m"]
    film = previous[max(previous)]
    n = film.pose[:3, 0]
    if n[0] < 0.65:
        raise ObservationPending("前一包袋面尚無可用的靠放方向")
    return n, float(n @ film.pose[:3, 3] - 0.007)


def seat_goal(packet, tip, film, previous, fixture, yaw=0.0, lean=0.0):
    """Keep the taught presentation and solve the wrist using the observed in-hand transform."""
    grip = np.linalg.solve(tip, film.pose)
    seat = np.asarray(packet["precision"]["seat"])
    wanted = seat @ nominal_grasp(packet)
    wanted[:3, :3] = Rotation.from_euler("zy", [yaw, lean], degrees=True).as_matrix() @ wanted[:3, :3]
    R = wanted[:3, :3]
    half = np.array([0.007, *list(film.size * 0.5)])
    # The offset of the lower seam from the fingertips also changes when the grip is high/low.
    wanted[2, 3] = fixture["deck_z_m"] + 0.003 + abs(R[2]) @ half
    n, plane = backing(previous, fixture)
    wanted[0, 3] = (plane - 0.002 - np.abs(n @ R) @ half - wanted[1:3, 3] @ n[1:]) / n[0]
    goal = wanted @ np.linalg.inv(grip)
    if distance(goal, seat) > 0.040 or angle(goal, seat) > 12.0:
        raise ObservationPending("持袋偏差超出本次局部放置修正範圍（40 mm / 12°）")
    return goal, wanted, grip


def registered_stages(stages, nominal, goal, tip, limits):
    xyz = goal[:3, 3] - nominal[:3, 3]
    spin = Rotation.from_matrix(goal[:3, :3] @ nominal[:3, :3].T).as_rotvec()
    adjusted = []
    for stage in stages:
        if stage.name not in ("seat_on_shelf", "release_on_shelf", "withdraw_from_shelf"):
            adjusted.append(stage)
            continue
        frames = [tip(q) for q in stage.targets]
        weights = np.ones(len(frames))
        if stage.name != "release_on_shelf":
            arc = np.r_[0.0, np.cumsum([distance(a, b) for a, b in zip(frames, frames[1:])])]
            if arc[-1] < 0.002:
                raise ValueError("放置路線缺少進入或退出距離")
            u = arc / arc[-1]
            weights = u * u * (3.0 - 2.0 * u)
            if stage.name == "withdraw_from_shelf":
                weights = 1.0 - weights
        points = []
        for q, frame, w in zip(stage.targets, frames, weights):
            target = Rotation.from_rotvec(w * spin).as_matrix() @ frame[:3, :3]
            points.append(shifted_joints(q, w * xyz, tip, limits, seat=True, rotation=target) if w else q)
        adjusted.append(replace(stage, targets=tuple(points)))
    return adjusted


class VisualShelf:
    def __init__(self, node, feedback, route):
        self.node = node
        self.feedback = feedback
        self.route = route
        self.fixture = route["fixture"]
        self.stock = {}
        self.grip = None
        self.held_size = None
        self.wanted = None
        self.opened = None
        self.pressing = None
        self.number = 0
        self.shelf_from_base=np.eye(4)

    def tip(self, q):
        return self.shelf_from_base @ self.node.base_from_world @ self.node.tip(q)

    def expected(self, tip):
        priors = {k: v.pose for k, v in self.stock.items()}
        if self.number and self.number not in priors:
            if self.opened is not None:
                priors[self.number] = self.opened
            else:
                grip = (
                    nominal_grasp(self.route["packets"][self.number - 1]) if self.grip is None else self.grip
                )
                priors[self.number] = tip @ grip
        return priors

    def prior_clear(self, tip, now):
        keys = set(self.stock)
        if not keys:
            return True
        if self.node.count_publishers(getattr(self.node,"pouch_topic","/cod_grasp/pouch_poses")) != 1 or not self.feedback.ready(
            self.node.scene_guard.digest, now
        ):
            return False
        try:
            self.feedback.poses(self.expected(tip), keys, keys, self.fixture, now=now, anchored=keys)
            return True
        except ObservationPending:
            return False

    def read(self, player, *, released=False, edge=False, check=None):
        since = time.time_ns()
        epoch = player.scene_resumes
        required = set(self.stock) | {self.number}
        standing = required if released else set(self.stock)

        def lookup(tip, stamp):
            nonlocal since, epoch
            tip=self.shelf_from_base@tip
            if player.scene_resumes != epoch:
                since, epoch = stamp, player.scene_resumes
            if self.node.count_publishers(getattr(self.node,"pouch_topic","/cod_grasp/pouch_poses")) != 1 or not self.feedback.ready(
                self.node.scene_guard.digest, stamp
            ):
                raise ObservationPending("等待與人手觀測器使用相同胸口外參的即時袋面觀測")
            measured = self.feedback.poses(
                self.expected(tip),
                required,
                standing,
                self.fixture,
                since=since,
                now=stamp,
                require_edge={self.number} if edge else (),
                anchored=set(self.stock),
            )
            if check is not None:
                check(tip, measured)
            return tip, measured

        return player.read_stationary_seal(lookup)

    def register_lift(self, player):
        """Require a witnessed base transform and an actual held pouch before the shelf traverse."""
        def witnessed(tip,stamp):
            T=self.feedback.base_from_shelf
            if T is None or not self.feedback.ready(self.node.scene_guard.digest,stamp):
                raise ObservationPending('等待多個編碼器姿勢、腕部與指尖深度交叉確認')
            return T
        base_from_shelf=player.read_stationary_seal(witnessed)
        self.shelf_from_base=np.linalg.inv(base_from_shelf)
        self.node.transfer_clearance.register_shelf(base_from_shelf)
        tip,seen=self.read(player)
        bag=seen[self.number]
        self.grip=np.linalg.solve(tip,bag.pose)
        self.held_size=bag.size.copy()
        self.node.transfer_clearance.observed_grip=self.grip.copy()
        self.node.transfer_clearance.observed_size=self.held_size.copy()

    def prepare(self, player, stages):
        from native import report

        while True:
            try:
                return self.plan_seat(player, stages)
            except ObservationPending as exc:
                report("optical_replan", packet=self.number, reason=str(exc))

    def plan_seat(self, player, stages):
        from native import report

        p = self.route["packets"][self.number - 1]

        def usable(tip, measured):
            seat_goal(p, tip, measured[self.number], {n: measured[n] for n in self.stock}, self.fixture)

        tip, measured = self.read(player, check=usable)
        film = measured[self.number]
        self.stock.update({n: measured[n] for n in self.stock})
        nominal = self.shelf_from_base @ np.asarray(p["precision"]["seat"])
        last_poll = 0.0

        def live_tip(q):
            nonlocal last_poll
            if time.monotonic() - last_poll > 0.035:
                self.node.pump(0.002)
                player.monitor()
                last_poll = time.monotonic()
            return self.tip(q)

        # A small change of presentation about the registered support can keep a wrist
        # away from a joint limit. Recompute both deck height and backing for each fit.
        for yaw, lean in ((0.0, 0.0), (-3.0, 0.0), (3.0, 0.0), (0.0, 3.0), (0.0, -3.0)):
            try:
                goal, wanted, grip = seat_goal(p, tip, film, self.stock, self.fixture, yaw, lean)
                if distance(goal,nominal)>.040 or angle(goal,nominal)>12.:
                    continue
                revised = registered_stages(stages, nominal, goal, live_tip, self.node.limits)
            except ValueError:
                continue
            break
        else:
            raise RuntimeError("架前依影像計算的五組放置姿勢均超出近端逆運動學範圍，已保持")
        # IK may take longer than a camera frame. Confirm the same grip and support
        # geometry at the stationary approach before committing the planned stroke.
        now_tip, checked = self.read(player)
        now_grip = np.linalg.solve(now_tip, checked[self.number].pose)
        if (
            distance(now_grip, grip) > 0.006
            or angle(now_grip, grip) > 4.0
            or any(
                distance(checked[k].pose, self.stock[k].pose) > 0.006
                or angle(checked[k].pose, self.stock[k].pose) > 4.0
                for k in self.stock
            )
        ):
            raise ObservationPending("架前規劃期間持袋或前袋位置改變")
        self.wanted, self.grip, self.held_size = wanted, grip, film.size.copy()
        self.node.transfer_clearance.observed_grip = grip.copy()
        self.node.transfer_clearance.observed_size = film.size.copy()
        last = next(s.targets[-1] for s in revised if s.name == "seat_on_shelf")
        self.node.precision_frames["seat"] = self.node.tip(last)
        report(
            "optical_seat_target",
            packet=self.number,
            delta_mm=((goal[:3, 3] - nominal[:3, 3]) * 1000).tolist(),
            wrist_angle_deg=angle(goal, nominal),
            grasp_offset_in_bag_m=np.linalg.inv(self.grip)[:3, 3].tolist(),
            observed_size_m=self.held_size.tolist(),
            presentation_adjustment_deg=[yaw, lean],
        )
        return revised

    def verify_release(self, player):
        def aligned(tip, seen):
            film = seen[self.number]
            if (
                abs(film.edge - self.fixture["deck_z_m"]) > 0.009
                or distance(film.pose, self.wanted) > 0.016
                or angle(film.pose, self.wanted) > 7.0
                or np.max(np.abs(film.size - self.held_size)) > 0.014
            ):
                raise ObservationPending("等待袋底接近架面、袋身對準本輪放置目標")

        _, seen = self.read(player, edge=True, check=aligned)
        film = seen[self.number]
        self.opened = film.pose.copy()
        from native import report

        report(
            "optical_release_verified",
            packet=self.number,
            bottom_z_m=film.edge,
            center_error_mm=1000 * distance(film.pose, self.wanted),
            angle_error_deg=angle(film.pose, self.wanted),
        )

    def inspect(self, player):
        from native import report

        _, seen = self.read(player, released=True, edge=True)
        self.stock.update(seen)
        f = seen[self.number]
        report(
            "optical_row_standing",
            packet=self.number,
            standing=list(seen),
            yaw_deg=float(np.degrees(np.arctan2(f.pose[1, 0], f.pose[0, 0]))),
            tilt_deg=tilt(f.pose),
            bottom_z_m=f.edge,
        )
        return f

    def face(self, player):
        """Make at most one measured front-corner push, retract to the same high waypoint and recheck."""
        from native import report
        from visual_release import facing_press

        f = self.inspect(player)
        if not f.press_resolved(self.feedback.registration_error):
            report(
                "visual_facing_skipped",
                packet=self.number,
                reason="camera registration or measured surface residual exceeds press stroke",
            )
            return
        prior = {n: v for n, v in self.stock.items() if n != self.number}
        normal, plane = backing(prior, self.fixture)
        anchor, _ = player.monitor()
        wrist = self.tip(anchor)
        yaw = np.arctan2(f.pose[1, 0], f.pose[0, 0])
        from trajectory_profile import Profile
        from motion import ARM_SPEED, FINGER_SPEED

        def line(origin, point, rotation):
            frame = self.tip(origin)
            start = frame[:3, 3]
            turn = Rotation.from_matrix(rotation @ frame[:3, :3].T).as_rotvec()
            steps = max(1, int(np.ceil(np.linalg.norm(point - start) / 0.012)))
            joints = []
            for u in np.linspace(0.0, 1.0, steps + 1)[1:]:
                self.node.pump(0.002)
                player.monitor()
                orientation = Rotation.from_rotvec(u * turn).as_matrix() @ frame[:3, :3]
                delta = start + u * (point - start) - self.tip(origin)[:3, 3]
                origin = shifted_joints(
                    origin, delta, self.tip, self.node.limits, joint_bound=0.85, rotation=orientation
                )
                joints.append(origin)
            return joints

        self.pressing = self.number
        try:
            failures = []
            for pitch in (0.0, 10.0, -10.0):
                rotation = Rotation.from_euler("y", pitch, degrees=True).as_matrix() @ wrist[:3, :3]
                action = facing_press(
                    f.pose[:3, 3],
                    f.pose[:3, :3],
                    normal,
                    plane,
                    self.fixture["deck_z_m"],
                    rotation,
                    maximum_stroke=0.003,
                )
                if action is None:
                    continue
                approach, goal, width = action
                q = (*anchor[:-1], width)
                try:
                    lead = line(q, approach, rotation)
                    near = line(lead[-1], goal - [0.007, 0, 0], rotation)
                    touch = line(near[-1], goal, rotation)
                except ValueError as exc:
                    failures.append(str(exc))
                    continue
                segments = (
                    [q],
                    lead,
                    near,
                    touch,
                    list(reversed([near[-1], *touch[:-1]])),
                    list(reversed([lead[-1], *near[:-1]])),
                    list(reversed([q, *lead[:-1]])),
                    [anchor],
                )
                current = anchor
                for points in segments:
                    plan = Profile(current, points, ARM_SPEED * 0.55, FINGER_SPEED)
                    if not self.clearance(plan, player, allow_facing_contact=True):
                        failures.append(self.node.transfer_clearance.shelf_blocker)
                        break
                    current = points[-1]
                else:
                    break
            else:
                report(
                    "visual_facing_skipped",
                    packet=self.number,
                    reason=failures or ["facing within band or no supported press"],
                )
                return
            report(
                "visual_facing_press",
                packet=self.number,
                lateral_y_m=float(goal[1]),
                wrist_pitch_adjustment_deg=pitch,
                max_stroke_into_film_m=0.003,
            )
            for index, points in enumerate(segments):
                if index in (2, 3):
                    verified = self.inspect(player)
                    if distance(verified.pose, f.pose) > 0.006 or angle(verified.pose, f.pose) > 4.0:
                        raise RuntimeError("整理前袋身位置改變，已停在接近位")
                    if index == 3:
                        actual_tip = self.tip(player.monitor()[0])
                        expected_tip = self.tip(near[-1])
                        if (
                            distance(actual_tip, expected_tip) > 0.002
                            or angle(actual_tip, expected_tip) > 1.5
                        ):
                            raise RuntimeError("整理前指尖未到量測接近位，已保持")
                player.follow(points, speed=ARM_SPEED * 0.55, correcting=True)
                player.settled(points[-1], dwell=0.25, precision=None)
        finally:
            self.pressing = None
        after = self.inspect(player)
        yaw_after = float(np.degrees(np.arctan2(after.pose[1, 0], after.pose[0, 0])))
        report(
            "visual_facing_result",
            packet=self.number,
            yaw_before_deg=float(np.degrees(yaw)),
            yaw_after_deg=yaw_after,
            improved=bool(abs(yaw_after) < abs(np.degrees(yaw))),
        )

    def clearance(self, path, player, allow_facing_contact=False):
        next_poll = 0.0

        def poll():
            nonlocal next_poll
            if time.monotonic() >= next_poll:
                self.node.pump(0.002)
                player.check_control()
                if (
                    not self.node.scene_guard.clear()
                    or self.node.count_publishers(self.node.scene_topic) != 1
                    or not self.feedback.ready(self.node.scene_guard.digest, time.time_ns())
                ):
                    raise RuntimeError("驗證視覺路徑時人手或工位狀況改變，已停留")
                next_poll = time.monotonic() + 0.025

        return self.node.transfer_clearance.shelf_path(path, self, allow_facing_contact, poll)
