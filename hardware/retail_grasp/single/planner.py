"""Single-pouch planning only. No motion clients or online ROS connections."""

from collections import deque
import json
import os
from pathlib import Path
import sys
import time
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kinematics import Model, tip_error
from route import ARM, FINGER, JOINTS, LEFT_FINGER

BASE = "openarm_body_link0"
TIP = "openarm_right_fingertip_center"
HAND = "openarm_left_hand"
NAMES = list(ARM["right"] + ARM["left"] + (FINGER, LEFT_FINGER))
IDENTITY = np.eye(3)
# Isaac research/shelf_restock/d415_cell.py OBSERVER_JOINTS, rig d415-column-forward-wrist-v1.
# This is the simulation endpoint only. Its initial joint state is not an entry trajectory.
D415_OBSERVER = np.array([0.2836, -0.7569, 0.3997, 1.5028, -0.0468, -0.6946, -0.3661])
LIFT_SPACING = 0.005
RETURN_PLANNER = "RRTConnectFine"
RETURN_SPACING = 0.003


def b3_approach(task, reference):
    """Resolve the same ordered poses along the aisle, then enter the clear B3 lane."""
    adjusted = reference.copy()
    for index in range(11, len(reference)):
        # Ease away from the cans before crossing the rail. Preserve the taught
        # wrist orientation and lift profile, including the assisted pickup.
        t = (index-10)/(len(reference)-11)
        weight = t*t*(3-2*t)
        goal = task.fk("right", reference[index], TIP)
        goal[0, 3] -= .093*weight
        goal[1, 3] += .094*weight
        adjusted[index] = task.ik(reference[index], goal)
    return adjusted


def supported_seam(frame, cells, occupied_front):
    # Check both the proposal and the FK result. A missing cell is unknown space.
    half = np.array([0.020, 0.075, 0.100])
    if frame[0, 3] + np.abs(frame[0, :3]) @ half > occupied_front - 0.010:
        return False
    seam = np.array([
        frame[:3, 3] + frame[:3, :3] @ np.array([0.020, v, -0.100])
        for v in np.linspace(-0.075, 0.075, 31)
    ])
    return all(tuple(pair) in cells for pair in np.floor(seam[:, :2] / 0.01).astype(int))

class IKResidual(ValueError):
    """A bounded miss may initiate a new solve. It never supplies a command."""

    def __init__(self, distance, angle):
        self.mm = float(distance * 1000)
        self.deg = float(np.rad2deg(angle))
        super().__init__(f"unreachable IK ({self.mm:.1f} mm, {self.deg:.1f} deg)")


def pose(r, x):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, x
    return t


def box(label, center, size, frame=BASE, rotation=IDENTITY):
    from geometry_msgs.msg import Pose
    from moveit_msgs.msg import CollisionObject
    from shape_msgs.msg import SolidPrimitive

    if not np.isfinite([center, size]).all() or min(size) <= 0:
        raise ValueError("bad obstacle extent")
    obj = CollisionObject(id=label, operation=CollisionObject.ADD)
    obj.header.frame_id = frame
    p = Pose()
    p.position.x, p.position.y, p.position.z = map(float, center)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(
        float, Rotation.from_matrix(rotation).as_quat()
    )
    obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(map(float, size)))]
    obj.primitive_poses = [p]
    return obj


def dense(path, spacing=0.035):
    yield path[0]
    for a, b in zip(path, path[1:]):
        count = max(1, int(np.ceil(np.sum(abs(b - a)) / spacing)))
        for i in range(1, count + 1):
            yield a + (b - a) * (i / count)


def timing(path, speed):
    """Stop-to-stop quintic lower durations per segment under existing ramp bounds."""
    delta = np.max(abs(np.diff(path, axis=0)), axis=1)
    accel, jerk = 0.014 * 4.5**2, 0.025 * 4.5**3
    durations = np.maximum.reduce(
        [delta * 1.875 / speed, np.sqrt(delta * 5.774 / accel), (delta * 60 / jerk) ** (1 / 3)]
    )
    return round(float(durations.sum()), 3)


class Planning:
    def __init__(self, node, request, *, xml=None):
        from moveit_msgs.srv import ApplyPlanningScene, GetStateValidity, GetMotionPlan, GetPlanningScene

        self.node = node
        self.clients = {}
        for kind, name in (
            (ApplyPlanningScene, "apply_planning_scene"),
            (GetPlanningScene, "get_planning_scene"),
            (GetStateValidity, "check_state_validity"),
            (GetMotionPlan, "plan_kinematic_path"),
        ):
            client = node.create_client(kind, "/" + name)
            if not client.wait_for_service(timeout_sec=15.0):
                raise RuntimeError("MoveIt unavailable: " + name)
            self.clients[kind] = client
        self.q = {k: float(request["joints"][k]) for k in NAMES}
        if xml is None:
            xml = Path("/scan/native.urdf").read_text()
        self.model = Model(xml)
        tree = ElementTree.fromstring(xml)
        self.limits = np.array(
            [
                [float(tree.find(f"joint[@name='{n}']/limit").get(key)) for key in ("lower", "upper")]
                for n in NAMES
            ]
        )
        # The idle left gripper may report the existing 2 mm closed-stop residual.
        # Normalize its planning geometry only; keep the request and feedback raw.
        left_lower = self.limits[NAMES.index(LEFT_FINGER), 0]
        if request.get('active') is True and left_lower == 0 and -.002 <= self.q[LEFT_FINGER] < left_lower:
            self.q[LEFT_FINGER] = left_lower
        self.count = 0
        self.failure = ""
        self.req = request
        self.update(request["scene"])

    def call(self, kind, req):
        import rclpy

        f = self.clients[kind].call_async(req)
        rclpy.spin_until_future_complete(self.node, f, timeout_sec=7.0)
        if not f.done() or f.result() is None:
            raise RuntimeError("MoveIt timed out")
        return f.result()

    def update(self, scene, lift_buffer=0.0):
        from moveit_msgs.srv import ApplyPlanningScene

        if "fixed_obstacles" in self.req:
            request = ApplyPlanningScene.Request()
            request.scene.is_diff = request.scene.robot_state.is_diff = True
            for name, bounds in self.req["fixed_obstacles"].items():
                lo, hi = np.asarray(bounds)
                request.scene.world.collision_objects.append(box(name, (lo + hi) / 2, hi - lo))
            placed = "placed_fixed_pouch" in self.req["fixed_obstacles"]
            if not placed and getattr(self, "fixed_slot_present", False):
                from moveit_msgs.msg import CollisionObject

                request.scene.world.collision_objects.append(
                    CollisionObject(id="placed_fixed_pouch", operation=CollisionObject.REMOVE))
            request.scene.allowed_collision_matrix = self.pedestal_matrix(("support",))
            if not self.call(ApplyPlanningScene, request).success:
                raise RuntimeError("MoveIt rejected the fixed workcell")
            self.fixed_slot_present = placed
            return
        (x0, y0), (x1, y1) = np.asarray(scene["visible_bounds_m"])
        h, x = scene["deck_z_m"], scene["board_x_m"]
        from active.pouch import reference_bounds
        lo, hi = reference_bounds(scene)
        # Include unobserved shelf margins and the historic feed fixture in the preview.
        obstacles = [
            box("support", [0, 0, -0.2375], [2.4, 2.4, 0.525]),
            box("feed_table", [0.04, -0.25, 0.026], [0.23, 0.35, 0.03]),
            box("feed_edge", [0.064, -0.217, 0.059], [0.009, 0.17, 0.036]),
            box("shelf", [x - 0.115, (y0 + y1) / 2, h - 0.025], [0.23, y1 - y0 + 0.04, 0.05]),
            box("backboard", [x + 0.010, 0, h + 0.155], [0.026, 0.66, 0.31]),
            box("reference_pouch", (lo + hi) / 2, hi - lo),
        ]
        if scene.get("fixture") == "x9-b3-037":
            cy = scene["occupied_center_m"][1]
            obstacles = [obj for obj in obstacles if obj.id not in ("shelf", "backboard")]
            # Keep all fixed obstacles in the same frame as the registered shelf.
            offset = x0 - .225
            obstacles.extend([
                box("shelf", [.350+offset, cy-.14, h-.025], [.250, .900, .050]),
                box("price_rail", [.216+offset, cy-.14, h+.003], [.021, .900, .036]),
                box("hooks", [.349+offset, cy-.14, h+.468], [.256, .900, .056]),
                # The observer's wrist can reach the lower hooks in bay 043.
                box("adjacent_hooks", [.352+offset, cy+.750, .471], [.266, .840, .066]),
                box("rack_rear", [.479+offset, cy-.14, h+.220], [.027, .900, .440]),
                box("left_stock", [.377+offset, cy+.232, h+.074], [.16, .182, .148]),
                box("right_stock", [.366+offset, cy-.46, h+.074], [.193, .260, .148]),
                box("inner_can", [.395+offset, cy-.291, h+.074], [.156, .156, .150]),
                box("end_post", [.178+offset, cy-.627, .18], [.035, .070, 1.30]),
            ])
        # Extra clearance around uncertain shelf geometry applies to the observation motion.
        # Restore the measured scene for the right arm's pre-contact forecast.
        for obj in obstacles:
            if obj.id in ("shelf", "backboard", "reference_pouch", "adjacent_hooks"):
                obj.primitives[0].dimensions = [
                    d + 2 * lift_buffer for d in obj.primitives[0].dimensions
                ]
        bounds = [*self.req.get("obstacles", []), *getattr(self, "bottom_boxes", [])]
        for i, (lo, hi) in enumerate(bounds):
            lo, hi = np.array(lo), np.array(hi)
            if lo.shape != (3,) or hi.shape != (3,) or np.any(hi <= lo):
                raise ValueError("invalid obstacle bounds")
            obstacles.append(box(f"observed_{i}", (lo + hi) / 2, hi - lo + 0.020))
        r = ApplyPlanningScene.Request()
        r.scene.is_diff = True
        r.scene.robot_state.is_diff = True
        r.scene.world.collision_objects = obstacles
        # Only the immobile pedestal is bolted to the work support. Keep *all* moving links active.
        r.scene.allowed_collision_matrix = self.pedestal_matrix(("support", "feed_table"))
        if not self.call(ApplyPlanningScene, r).success:
            raise RuntimeError("MoveIt scene rejected")

    def pedestal_matrix(self, fixtures):
        return self.contact_matrix([(BASE, fixture) for fixture in fixtures], True)

    def contact_matrix(self, pairs, enabled):
        from moveit_msgs.srv import GetPlanningScene
        from moveit_msgs.msg import PlanningSceneComponents, AllowedCollisionEntry

        query = GetPlanningScene.Request()
        query.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        acm = self.call(GetPlanningScene, query).scene.allowed_collision_matrix
        for first, second in pairs:
            for n in (first, second):
                if n not in acm.entry_names:
                    acm.entry_names.append(n)
                    for row in acm.entry_values:
                        row.enabled.append(False)
                    acm.entry_values.append(
                        AllowedCollisionEntry(enabled=[False] * len(acm.entry_names))
                    )
            i, j = acm.entry_names.index(first), acm.entry_names.index(second)
            acm.entry_values[i].enabled[j] = enabled
            acm.entry_values[j].enabled[i] = enabled
        return acm

    def state(self, side, q, bag=None, finger=None):
        from sensor_msgs.msg import JointState
        from moveit_msgs.msg import RobotState, AttachedCollisionObject

        joints = {**self.q, **dict(zip(ARM[side], q))}
        if finger is not None:
            joints[FINGER] = finger
        # The wrist box is a provisional envelope for the camera and connector.
        payload = [
            AttachedCollisionObject(
                link_name=HAND,
                object=box("wrist_camera", [0.0, 0.0, 0.035], [0.20, 0.20, 0.16], HAND),
                touch_links=[
                    HAND,
                    "openarm_left_link7",
                    "openarm_left_link6",
                    "openarm_left_left_finger",
                    "openarm_left_right_finger",
                ],
            )
        ]
        if bag is not None:
            joints[FINGER] = 0.0025 if finger is None else finger
            payload.append(
                AttachedCollisionObject(
                    link_name=TIP,
                    touch_links=[
                        "openarm_right_" + k
                        for k in ("hand", "left_finger", "right_finger", "fingertip_center")
                    ],
                    object=box("carried_pouch", bag[:3, 3], [0.040, 0.15, 0.20], TIP, bag[:3, :3]),
                )
            )
        positions = np.array([float(joints[n]) for n in NAMES])
        # Float32 PhysX/ROS serialization can put a limit endpoint a fraction
        # of a micrometre (or microradian) beyond its decimal URDF value.
        # Normalize only that numerical band; actual out-of-range states fail.
        epsilon = 1e-6
        lower, upper = self.limits.T
        outside = ~np.isfinite(positions) | (positions < lower - epsilon) | (positions > upper + epsilon)
        if outside.any():
            details = [
                f"{name}={position:.7g} outside [{lo:.7g}, {hi:.7g}]"
                for name, position, (lo, hi), invalid in zip(NAMES, positions, self.limits, outside, strict=True)
                if invalid
            ]
            raise ValueError("joint outside V10 bounds. " + ", ".join(details))
        positions = np.clip(positions, self.limits[:, 0], self.limits[:, 1]).tolist()
        return RobotState(
            joint_state=JointState(name=NAMES, position=positions),
            is_diff=False,
            attached_collision_objects=payload,
        )

    def valid(self, side, q, bag=None, finger=None):
        if not self.valid_state(side, q, bag, finger):
            return False
        offset = getattr(self, "command_trim", None)
        if offset is None:
            return True
        # During re-planning check both the intended joints and the positions
        # that Player.trimmed will actually command. Never carry trim across requests.
        saved = self.q
        joints = {**saved, **dict(zip(ARM[side], q))}
        try:
            self.q = joints
            for name, delta, (lo, hi) in zip(NAMES[:14], offset, self.limits[:14]):
                joints[name] = min(hi, max(lo, joints[name] + delta))
            return self.valid_state(side, [joints[k] for k in ARM[side]], bag, finger)
        finally:
            self.q = saved

    def valid_state(self, side, q, bag=None, finger=None):
        return self.check_state(self.state(side, q, bag, finger))

    def check_state(self, state):
        from moveit_msgs.srv import GetStateValidity

        req = GetStateValidity.Request(robot_state=state, group_name="")
        result = self.call(GetStateValidity, req)
        self.count += 1
        if not result.valid:
            depths = [c.depth for c in result.contacts if np.isfinite(c.depth)]
            self.contact_depth_mm = round(1000 * max(depths), 2) if depths else None
            self.failure = (
                ",".join(sorted({c.contact_body_1 + "/" + c.contact_body_2 for c in result.contacts}))
                or "invalid state"
            )
        return result.valid

    def support_hint(self):
        """Test stationary support alternatives offline. Never substitute a measured start."""
        for names in ARM.values():
            if any(abs(self.q[names[i]]) > b for i, b in ((0, .20), (1, .20), (3, .28))):
                return None
        start = np.array([self.q[n] for n in ARM["left"]])
        lo, hi = self.limits[NAMES.index(ARM["left"][1])]
        y0 = self.fk("left", start, HAND)[1, 3]
        self.update(self.req["scene"], lift_buffer=.020)
        try:
            # Search only near the supported, hanging posture. No interpolation
            # from the colliding start and no candidate joints in the response.
            for outward in (.060, .070, .080, .050, .040):
                test = start.copy()
                test[1] -= outward
                if abs(test[1]) > .20 or not lo <= test[1] <= hi:
                    continue
                y = self.fk("left", test, HAND)[1, 3]
                if not .015 <= y - y0 <= .050:
                    continue
                state = self.state("left", test)
                wrist = next(item.object for item in state.attached_collision_objects
                             if item.object.id == "wrist_camera")
                camera = wrist.primitives[0]
                # Add 10 mm on every face for this stationary suggestion only.
                camera.dimensions = [float(d) + .020 for d in camera.dimensions]
                if not self.check_state(state):
                    continue
                if self.observer_bypass(test, D415_OBSERVER) is None:
                    continue
                return {
                    "motion_authority": False,
                    "outward_mm": round(float(y - y0) * 1000, 1),
                    "hand_y_mm": round(float(y0) * 1000, 1),
                    "suggested_hand_y_mm": round(float(y) * 1000, 1),
                    "extra_wrist_margin_mm": 10,
                }
            return None
        finally:
            self.update(self.req["scene"])

    def observer_bypass(self, start, goal, *, spacing=LIFT_SPACING):
        """Try a shoulder detour on long left-arm lifts and returns, in either direction."""
        if abs(goal[3] - start[3]) < 0.8:
            return None
        # Seed from the shoulder offsets in a checked shelf detour. Rebuild
        # both spans from this request and recheck the full padded scene.
        via = (start + goal) / 2
        via[:2] += [0.40, -0.30]
        lo, hi = self.limits[7:14].T
        if np.any(via < lo) or np.any(via > hi):
            return None
        path = np.array([start, via, goal])
        if all(self.valid("left", q) for q in dense(path, spacing=spacing)):
            return path
        return None

    def plan(self, side, start, goal, bag=None, *, planner_id="RRTConnect"):
        from moveit_msgs.srv import GetMotionPlan
        from moveit_msgs.msg import Constraints, JointConstraint

        for key, q in (("start", start), ("goal", goal)):
            if not self.valid(side, q, bag):
                raise ValueError(key + " collision " + self.failure)
        returning = planner_id == RETURN_PLANNER
        if self.req.get("active") and not self.req.get("force_rrt"):
            direct = np.array([start, goal])
            spacing = LIFT_SPACING if side == "left" else 0.012
            if returning:
                spacing = RETURN_SPACING
            if all(self.valid(side, q, bag) for q in dense(direct, spacing=spacing)):
                return direct
            if side == "left" and bag is None:
                detour = self.observer_bypass(start, goal, spacing=spacing)
                if detour is not None:
                    return detour
        query = GetMotionPlan.Request()
        motion = query.motion_plan_request
        motion.group_name = side + "_arm"
        motion.pipeline_id = "ompl"
        motion.planner_id = planner_id
        motion.start_state = self.state(side, start, bag)
        motion.allowed_planning_time = 2.0
        motion.num_planning_attempts = 2
        motion.max_velocity_scaling_factor = 0.1
        motion.max_acceleration_scaling_factor = 0.1
        motion.goal_constraints = [
            Constraints(
                joint_constraints=[
                    JointConstraint(
                        joint_name=n,
                        position=float(v),
                        tolerance_above=0.0003,
                        tolerance_below=0.0003,
                        weight=1.0,
                    )
                    for n, v in zip(ARM[side], goal)
                ]
            )
        ]
        res = self.call(GetMotionPlan, query).motion_plan_response
        if res.error_code.val != 1:
            raise ValueError("OMPL " + str(res.error_code.val))
        tr = res.trajectory.joint_trajectory
        order = [tr.joint_names.index(n) for n in ARM[side]]
        path = np.array([np.array(p.positions)[order] for p in tr.points])
        if (
            len(path) < 2
            or not np.isfinite(path).all()
            or np.max(abs(path[0] - start)) > 0.001
            or np.max(abs(path[-1] - goal)) > 0.001
        ):
            raise ValueError("inconsistent path endpoints")
        path[0], path[-1] = start, goal
        # Keep shortcut checks dense for the narrow post-placement return.
        spacing = RETURN_SPACING if returning else 0.035
        if not all(self.valid(side, q, bag) for q in dense(path, spacing)):
            raise ValueError("interpolated collision " + self.failure)
        # Only remove knots when every replacement span passes the same dense collision test.
        compact = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not all(self.valid(side, q, bag) for q in dense([path[i], path[j]], spacing)):
                j = i + max(1, (j - i) // 2)
            compact.append(path[j])
            i = j
        return np.asarray(compact)

    def fk(self, side, q, link):
        frames = self.model.frames({**self.q, **dict(zip(ARM[side], q))})
        return np.linalg.solve(frames[BASE], frames[link])

    def ik(self, seed, goal, side="right", link=TIP):
        def residual(q):
            cur = self.fk(side, q, link)
            r = Rotation.from_matrix(cur[:3, :3].T @ goal[:3, :3]).as_rotvec()
            return np.r_[cur[:3, 3] - goal[:3, 3], 0.11 * r, 0.001 * (q - seed)]

        lo, hi = (self.limits[:7] if side == "right" else self.limits[7:14]).T
        sol = least_squares(residual, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=85)
        e, a = tip_error(self.fk(side, sol.x, link), goal)
        if e > 0.003 or a > np.deg2rad(2):
            raise IKResidual(e, a)
        return sol.x

    def view_coverage(self, path):
        if "chest" not in self.req:
            return {}
        source = self.req["chest"]
        cam = np.linalg.inv(np.asarray(source["base_from_chest"]))
        k = np.array(source["K"])
        height, width = source["size"]
        visible = []
        clearance = []
        corners = np.array(
            [[x, y, z, 1.0] for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.045, 0.115)]
        )
        for q in dense(path):
            hand = self.fk("left", q, HAND)
            v = (cam @ hand)[:3, 3]
            x, y, z = k @ v
            visible.append(bool(z > 0 and 0 <= x < width * z and 0 <= y < height * z))
            clearance.append(float(np.min(corners @ hand[2]) - 0.025))
        return dict(
            hand_visible=sum(visible),
            sampled=len(visible),
            proxy_bottom_above_buffer_mm=round(min(clearance) * 1000, 2),
        )

    def placement_view(self):
        """Rank nearby observation poses before lift; never authorize a path here."""
        camera = self.req["wrist_rgb"]
        k = np.asarray(camera["K"])
        size = np.asarray(camera["size"])[::-1]
        points = np.array([*self.req["slots"], self.req["scene"]["occupied_center_m"]])
        ranked = []
        for shoulder in (0., .12, .16):
            for outward in (0., -.10, -.16):
                goal = D415_OBSERVER.copy()
                goal[:2] += [shoulder, outward]
                lo, hi = self.limits[7:14].T
                if np.any(goal < lo) or np.any(goal > hi):
                    continue
                hand = self.fk("left", goal, HAND)
                optical = hand @ camera["hand_from_wrist"]
                uvz = (points - optical[:3, 3]) @ optical[:3, :3] @ k.T
                if np.any(uvz[:, 2] <= 0):
                    continue
                uv = uvz[:, :2] / uvz[:, 2:]
                margin = np.minimum(uv, size - uv).min()
                if not margin > 0:
                    continue
                center = (hand @ [0., 0., .035, 1.])[:3]
                separation = np.linalg.norm(points - center, axis=1).min()
                ranked.append((separation, margin, goal))
        for separation, margin, goal in sorted(ranked, key=lambda row: row[:2], reverse=True):
            if self.valid("left", goal):
                return goal, dict(center_distance_m=float(separation), edge_px=float(margin))
        return None

    def wrist_margins(self, goal, targets):
        """Frustum margins of the native image and the crop actually sent to Thor."""
        camera = self.req["observer_camera"]
        k = np.asarray(camera["K"])
        size = np.asarray(camera["size"])[::-1]
        optical = self.fk("left", goal, HAND) @ np.asarray(camera["hand_from_wrist"])
        xyz = (targets-optical[:3, 3]) @ optical[:3, :3]
        depth = np.maximum(xyz[:, 2:], 1e-6)
        uv = (xyz @ k.T)[:, :2]/depth
        native = np.minimum(uv/size, 1.-uv/size)
        thor = .5 - abs(xyz[:, :2]/depth)*(160./np.tan(np.deg2rad(25.)))/[320., 240.]
        margin = np.minimum(native, thor).min(axis=1)
        return np.where(xyz[:, 2] > .08, margin, -np.inf), optical[:3, 3]

    def placement_camera(self, q, frame, bag=None, push=None):
        """At a stopped boundary, choose a local left view of today's pouch and push corridor."""
        from active.pouch import reference_bounds
        from relative_boxes import HELD_SIZE
        start = np.array(q[:7])
        if not self.req.get("observer_camera"):
            return dict(path=[], reason="missing wrist intrinsics")
        scene = self.req["scene"]
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        corners = (signs*HELD_SIZE/2) @ frame[:3, :3].T + frame[:3, 3]
        rear_lo, rear_hi = reference_bounds(scene)
        front, row, deck = rear_lo[0], scene["occupied_center_m"][1], scene["deck_z_m"]
        corridor = np.array([[x, row+y, deck+z] for x in (front-.15, front-.03)
                             for y in (-.045, .045) for z in (.04, .10)])
        rear_face = np.array([[front, y, z] for y in (rear_lo[1], rear_hi[1])
                              for z in (deck+.01, deck+.195)])
        palm = self.fk("right", q[7:14], "openarm_right_hand")[:3, 3]
        tip = self.fk("right", q[7:14], TIP)
        blockers = palm + np.linspace(0., .65, 4)[:, None]*(tip[:3, 3]-palm)
        # Weight the bottom corners twice and keep the rear pouch and both
        # fingertips framed throughout the proposed push as well as at rest.
        targets = np.vstack((corners, corners[signs[:, 2]<0], corridor, rear_face))
        finger_targets = []
        for joints, opening in [(q[7:14], q[-1]), *((j, .04) for j in (push or []))]:
            tool = self.fk("right", joints, TIP)
            local = np.array([[x, side*opening, z] for side in (-1, 1)
                              for x in (-.01,.01) for z in (-.025,.006)])
            finger_targets.extend(local @ tool[:3, :3].T + tool[:3, 3])
        all_targets = np.vstack((targets, finger_targets))
        def score(goal):
            margins, eye = self.wrist_margins(goal, all_targets)
            margin, fingers = margins[:len(targets)], margins[len(targets):]
            rays = targets-eye
            depths = np.linalg.norm(rays, axis=1)
            unit = rays/depths[:, None]
            along = (blockers-eye) @ unit.T
            radius = np.linalg.norm((blockers-eye)[:, None, :] - along[:, :, None]*unit, axis=2)
            blocked = ((radius<.027) & (along>0.) & (along<depths-.025)).any(axis=0)
            visible = (margin>=.025) & ~blocked
            covered = int(visible.sum() + (fingers>=.025).sum())
            return covered, round(float(np.clip(margins.min(), -1, 1)), 4)
        before = score(start)
        candidates = []
        lo, hi = self.limits[7:14].T
        for shoulder, elbow in ((0.,0.),(.16,0.),(-.16,0.),(0.,.16),(0.,-.16)):
            for wrist in (-.22,-.11,0.,.11,.22):
                for roll in (-.22,0.,.22):
                    goal = start.copy()
                    goal[[1,3,5,6]] += [shoulder,elbow,wrist,roll]
                    if np.any(goal<lo) or np.any(goal>hi) or np.allclose(goal,start):
                        continue
                    rank = score(goal)
                    if rank[0]>before[0] or rank[0]==before[0] and rank[1]>=before[1]+.025:
                        candidates.append((rank,-np.linalg.norm(goal-start),goal))
        info = dict(before=list(before), target_count=len(all_targets))
        self.update(scene, lift_buffer=.02)
        try:
            for rank, _, goal in sorted(candidates,key=lambda v:v[:2],reverse=True):
                path = np.array([start,goal])
                if all(self.valid("left", a, bag, q[-1]) for a in dense(path, .012)):
                    return dict(path=path.tolist(), after=list(rank), **info)
        finally:
            self.update(scene)
        return dict(path=[], after=list(before), **info)

    def workcell_views(self):
        """Rank optical poses by how much of the feed and the full shelf pouch fits on screen."""
        scene, example = self.req["scene"], self.record()
        half = np.array([.012, .072, .096])
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
        shelf = np.array([*self.req["slots"][:1], scene["occupied_center_m"]])
        targets = np.vstack([center + corners for center in shelf] +
                            [example["feed_center_m"] + corners @ np.asarray(example["feed_rotation"]).T])
        pickup_frame = np.eye(4)
        pickup_frame[:3, :3], pickup_frame[:3, 3] = example["feed_rotation"], example["feed_center_m"]
        grasp = np.linalg.solve(example["precision"]["pickup"], pickup_frame)
        carry = next(step["q"] for step in example["segments"] if step["name"] == "carry")
        if scene.get("fixture") == "x9-b3-037":
            carry = b3_approach(self, np.asarray(carry))
        for index in np.linspace(0, len(carry)-1, 4, dtype=int):
            pouch = self.fk("right", carry[index], TIP) @ grasp
            targets = np.vstack([targets, corners @ pouch[:3, :3].T + pouch[:3, 3]])
        candidates = []
        lo, hi = self.limits[7:14].T
        for shoulder in (0., -.35, -.58, -.76, -.91):
            for elbow in (-.40, -.16, 0., .19):
                for roll in (0., -.40, -.80, -1.10):
                    for sweep, yaw, pitch in ((0., 0., 0.), (0., .30, 0.), (.16, .30, 0.), (0., -.30, 0.), (0., 0., -.25)):
                        goal = D415_OBSERVER.copy()
                        goal[[0, 1, 3, 4, 5, 6]] += [sweep, shoulder, elbow, yaw, pitch, roll]
                        if np.any(goal < lo) or np.any(goal > hi):
                            continue
                        border, _ = self.wrist_margins(goal, targets)
                        if not np.isfinite(border).all():
                            continue
                        coverage, worst = float(np.mean(border >= .025)), float(border.min())
                        score = (coverage, worst, -np.linalg.norm(goal-D415_OBSERVER))
                        candidates.append((score, goal, dict(visible_corners=round(coverage*len(targets)),
                              total_corners=len(targets), min_margin_fraction=round(worst, 4))))
        return sorted(candidates, key=lambda row: row[0], reverse=True)

    def view(self):
        self.update(self.req["scene"], lift_buffer=0.02)
        try:
            if self.req.get("grasp_test") and self.req.get("observer_camera"):
                views = self.workcell_views()
                if self.req["scene"].get("fixture") != "x9-b3-037":
                    views = views[:12]
                for _, goal, score in views:
                    if self.valid("left", goal):
                        attempt = self.lift(goal)
                        if "path" in attempt:
                            return dict(attempt, target="Full pouch and shelf view", projection=score)
            if (self.req.get("active") and self.req.get("wrist_rgb") and self.req.get("slots")
                    and not self.req.get("attended_observer") and not self.req.get("lift_only")):
                selected = self.placement_view()
                if selected is not None:
                    goal, score = selected
                    attempt = self.lift(goal)
                    if "path" in attempt:
                        return dict(attempt, target="D415 placement observer", projection=score)
                    if any(r.startswith("start collision") for r in attempt.get("hold", [])):
                        return attempt
            primary = self.lift()
            if (not self.req.get("active") or "path" in primary or
                    any(reason.startswith("start collision") for reason in primary.get("hold", []))):
                return primary
            # If the nominal observer is blocked, try other viewing endpoints
            # from the same measured start, inside the same padded scene.
            candidates = [(1, -0.16), (5, 0.16), (5, -0.16), (1, 0.10)]
            if self.req.get("attended_observer"):
                candidates.extend((j, d) for d in (-0.12, 0.12, -0.24, 0.24, -0.32, 0.32)
                                  for j in (0, 2, 3, 1))
            for joint, delta in candidates:
                goal = D415_OBSERVER.copy()
                goal[joint] += delta
                lo, hi = self.limits[NAMES.index(ARM["left"][joint])]
                if not lo <= goal[joint] <= hi or not self.valid("left", goal):
                    continue
                other = self.lift(goal)
                if "path" in other:
                    other.update(target="alternate D415 observer", nominal_hold=primary["hold"])
                    return other
            return primary
        finally:
            self.update(self.req["scene"])

    def lift(self, goal=None):
        """First reach the Isaac observer pose. Never aim from the hanging wrist frame."""
        start = np.array([self.q[n] for n in ARM["left"]])
        if goal is None:
            goal = D415_OBSERVER.copy()
        meta = dict(
            shelf_buffer_m=0.02,
            target="Isaac D415 stocking observer",
            mount="unverified, await raised observation",
            motion_authority=False,
        )
        lift = float(self.fk("left", goal, HAND)[2, 3] - self.fk("left", start, HAND)[2, 3])
        if lift < 0.08:
            return dict(meta, strategy="HOLD", hold=["observer would not raise the hand 80 mm"])
        direct = np.array([start, goal])
        blocked = []
        tests = 0
        for q in dense(direct, spacing=LIFT_SPACING):
            tests += 1
            if not self.valid("left", q):
                if tests == 1 and self.req.get("active"):
                    # A path search cannot repair a colliding measured origin.
                    return dict(meta, strategy="HOLD", direct_checks=1, direct_blocked=1,
                                contacts=[self.failure], start_contact_mm=self.contact_depth_mm,
                                hold=["start collision " + self.failure])
                blocked.append(self.failure)
        meta.update(direct_checks=tests, direct_blocked=len(blocked), contacts=sorted(set(blocked)))
        path = direct
        if blocked:
            path = None
            failures = []
            if self.req.get("scene", {}).get("fixture") == "x9-b3-037":
                # Turn the shoulder out before lifting past the rail. The old
                # seed left under 1 mm beyond the padded shelf in the survey.
                # Live endpoints and the full MoveIt recheck remain mandatory.
                outboard = [.556565, -.619119, .231050, .798648, .269233, -.363214, -.287012]
                candidate = np.array([start, outboard, goal])
                if all(self.valid("left", q) for q in dense(candidate, spacing=LIFT_SPACING)):
                    path = candidate
                    meta["observer_waypoint"] = "outboard"
            for _ in range(3 if path is None else 0):
                try:
                    candidate = self.plan("left", start, goal)
                    if not all(self.valid("left", q) for q in dense(candidate, spacing=LIFT_SPACING)):
                        raise ValueError("dense recheck " + self.failure)
                    path = candidate
                    break
                except ValueError as exc:
                    failures.append(str(exc))
                    if str(exc).startswith(("start collision", "goal collision")):
                        break
            if path is None:
                return dict(meta, strategy="HOLD", hold=list(dict.fromkeys(failures)))
        samples = list(dense(path, spacing=LIFT_SPACING))
        trace = [self.fk("left", q, HAND)[:3, 3].tolist() for q in dense(path)]
        return dict(
            meta,
            strategy="REPLAN" if blocked else "DIRECT",
            path=path.tolist(),
            validated_samples=len(samples),
            coverage=self.view_coverage(path),
            hand_lift_m=lift,
            hand_trace_m=trace,
            aim_requires_new_frame=True,
        )

    def align(self):
        """Recenter a verified print only after an actual raised observation."""
        ray = np.asarray(self.req["raised_target_ray"], dtype=float)
        if ray.shape != (3,) or not np.isfinite(ray).all() or ray[2] <= 0:
            return dict(hold=["invalid raised print bearing"])
        transverse = np.linalg.norm(ray[:2])
        angle = np.arctan2(transverse, ray[2])
        info = dict(error_deg=float(np.degrees(angle)), motion_authority=False)
        # Three degrees is an image-centering tolerance, not a position error bound.
        if angle <= np.deg2rad(3.0):
            return dict(info, strategy="KEEP")
        if "hand_from_wrist" not in self.req:
            return dict(info, strategy="HOLD", hold=["re-aim needs measured hand-to-wrist transform"])
        start = np.asarray([self.q[n] for n in ARM["left"]])
        mount = np.asarray(self.req["hand_from_wrist"])
        camera = self.fk("left", start, HAND) @ mount
        rotation = Rotation.from_rotvec(np.array([-ray[1], ray[0], 0.0]) * angle / transverse)
        camera[:3, :3] = camera[:3, :3] @ rotation.as_matrix()
        self.update(self.req["scene"], lift_buffer=0.02)
        try:
            end = self.ik(start, camera @ np.linalg.inv(mount), "left", HAND)
            path = np.array([start, end])
            if not all(self.valid("left", q) for q in dense(path, spacing=LIFT_SPACING)):
                raise ValueError("re-aim collision " + self.failure)
            return dict(
                info,
                strategy="RECHECK",
                path=path.tolist(),
                hold=["capture again after proposed re-aim"],
            )
        except ValueError as exc:
            return dict(info, strategy="HOLD", hold=[str(exc)])
        finally:
            self.update(self.req["scene"])

    def pickup(self):
        # Preserve packet 1, including the operator-assisted feed. No hand-to-gripper handoff.
        steps = {s["name"]: s for s in self.record()["segments"]}
        checked = []
        last = np.array([self.q[name] for name in ARM["right"]])
        try:
            entry = self.plan("right", last, np.asarray(steps["approach"]["q"][0]))
        except ValueError as exc:
            return dict(checked=checked, hold=["entry " + str(exc)])
        last = entry[-1]
        previous_finger = self.q[FINGER]
        for name in ("approach", "descend", "close", "lift"):
            step = steps[name]
            finger = step["finger_m"]
            path = np.array(step["q"])
            path = np.vstack([last, path])
            for position in np.linspace(
                previous_finger, finger, 1 + int(np.ceil(abs(previous_finger - finger) / 0.001))
            ):
                if not self.valid("right", last, finger=float(position)):
                    return dict(checked=checked, hold=[name + " finger sweep " + self.failure])
            previous_finger = finger
            for q in dense(path):
                if not self.valid("right", q, finger=finger):
                    return dict(checked=checked, hold=[name + " " + self.failure])
            checked.append(name)
            last = path[-1]
        if self.req.get("grasp_test") is True:
            from active.worker import grasp_transform

            # The package starts supported on the feed surface.
            if not self.valid("right", last, grasp_transform(self.record()), finger=finger):
                return dict(checked=checked, hold=["lift endpoint " + self.failure])
        return dict(
            checked=checked,
            entry=entry.tolist(),
            entry_from_rest_checked=True,
            contact_verified=False,
            bag_modeled_after_lift_only=True,
            operator_places_then_withdraws=True,
        )

    @staticmethod
    def record():
        return json.loads((Path(__file__).resolve().parents[1] / "taught-route.json").read_text())["packets"][0]

    def challenge(self, nominal, bag):
        # Insert a virtual obstruction at an interior tool pose, away from both endpoints.
        path = np.asarray(nominal["carry"])
        samples = list(dense(path))
        positions = np.array([self.fk("right", q, TIP)[:3, 3] for q in samples])
        separation = np.minimum(
            np.linalg.norm(positions - positions[0], axis=1),
            np.linalg.norm(positions - positions[-1], axis=1),
        )
        center = positions[np.argmax(separation)]
        bounds = [(center - 0.030).tolist(), (center + 0.030).tolist()]
        self.req.setdefault("obstacles", []).append(bounds)
        self.update(self.req["scene"])
        if all(self.valid("right", q, bag) for q in samples):
            raise ValueError("virtual obstacle did not invalidate original carry")
        collision = self.failure
        begin = time.monotonic()
        try:
            other = self.plan("right", path[0], path[-1], bag)
            approach = np.array(nominal["approach"])
            if not all(self.valid("right", q, bag) for q in dense(approach)):
                raise ValueError("approach blocked " + self.failure)
            down = nominal["final_descent"].get("waypoints")
            if not down or not all(
                self.valid("right", q, bag) for q in dense(np.array(down), spacing=0.008)
            ):
                raise ValueError("near-shelf descent unavailable or blocked")
            decision = dict(status="REPLAN", carry=other.tolist())
        except ValueError as exc:
            decision = dict(status="HOLD", reason=str(exc))
        return dict(
            virtual_box_m=bounds,
            original_collision=collision,
            **decision,
            replan_and_check_s=round(time.monotonic() - begin, 3),
        )

    def supported_pose(self, frame, cells):
        return supported_seam(frame, cells, self.req["scene"]["occupied_front_m"])

    def seat_pose(self, target):
        bottom = np.abs(target[2, :3]) @ np.array([0.020, 0.075, 0.100])
        final = target.copy()
        final[2, 3] = self.req["scene"]["deck_z_m"] + bottom + 0.004
        return final

    def fit_angles(self, above, bag, slot, tilt, yaw, *, grip_yaw=None):
        """Optimize the two free orientation coordinates at the same measured slot."""
        angles = np.array([tilt, yaw])
        inv_bag = np.linalg.inv(bag)

        def residual(x):
            q, (pitch, heading) = x[:7], x[7:]
            frame = pose(Rotation.from_euler("zy", [heading, pitch]).as_matrix(), slot)
            goal = self.seat_pose(frame) @ inv_bag
            tool = self.fk("right", q, TIP)
            rotation = Rotation.from_matrix(tool[:3, :3].T @ goal[:3, :3]).as_rotvec()
            # Prefer a bent elbow to leave reach for withdrawal. This is a soft
            # cost only. Re-solve all waypoints and check the actual exit below.
            return np.r_[tool[:3, 3] - goal[:3, 3], 0.11 * rotation, 0.001 * (q - above),
                         0.003 * (x[7:] - angles), 0.01 * min(q[3] - 0.18, 0.0)]

        lo, hi = self.limits[:7].T
        radius = np.deg2rad(6.0)
        yaw_lo, yaw_hi = (-.28, 0.) if grip_yaw is None else (grip_yaw-.40, grip_yaw+.40)
        lower = np.r_[lo, np.maximum([0.0, yaw_lo], angles - radius)]
        upper = np.r_[hi, np.minimum([0.24, yaw_hi], angles + radius)]
        fit = least_squares(residual, np.r_[above, angles], bounds=(lower, upper), max_nfev=45)
        return tuple(map(float, fit.x[7:]))

    def seating(self, above, bag, target, *, steps=4):
        # Predict a guarded approach to the shelf. No commanded contact or opening.
        deck = self.req["scene"]["deck_z_m"]
        final = self.seat_pose(target)
        path = [above]
        try:
            for amount in np.linspace(0.0, 1.0, steps + 1)[1:]:
                frame = target + amount * (final - target)
                q = self.ik(path[-1], frame @ np.linalg.inv(bag))
                if np.max(abs(q - path[-1])) > 0.13:
                    raise ValueError("local IK branch changed")
                path.append(q)
            gaps = []
            for q in dense(path, spacing=0.008):
                if not self.valid("right", q, bag):
                    raise ValueError("near-shelf collision " + self.failure)
                t = self.fk("right", q, TIP) @ bag
                gap = t[2, 3] - deck - np.abs(t[2, :3]) @ np.array([0.020, 0.075, 0.100])
                gaps.append(gap)
            if min(gaps) < 0.002 or max(np.diff(gaps)) > 0.0005:
                raise ValueError("non-monotone approach or insufficient modeled clearance")
            dist, angle = tip_error(self.fk("right", path[-1], TIP), final @ np.linalg.inv(bag))
            if self.req.get("active"):
                cells = {tuple(pair) for pair in self.req.get("deck_cells", [])}
                if not self.supported_pose(t, cells):
                    raise ValueError("solved seam outside observed support or occupied clearance")
            return dict(
                tip_error_mm=round(dist * 1000, 3),
                tip_error_deg=round(float(np.rad2deg(angle)), 3),
                waypoints=np.array(path).tolist(),
                modeled_gap_mm=round(gaps[-1] * 1000, 2),
                contact_verified=False,
            )
        except IKResidual as exc:
            failure = dict(hold=[str(exc)])
            if exc.mm <= 8.0 and exc.deg <= 5.0:
                failure["recoverable_ik"] = dict(mm=exc.mm, deg=exc.deg)
            return failure
        except ValueError as exc:
            return dict(hold=[str(exc)])

    def raised_alignment(self, above, goal, bag, rise):
        """Build backwards from the reachable slot. Cross its lip at constant pouch height."""
        from active.pouch import SHELF_RISES, pouch_bottom

        if rise not in SHELF_RISES:
            raise ValueError("invalid shelf overflight height")
        over = goal.copy()
        over[2, 3] += 0.044 + rise
        front = over.copy()
        front[0, 3] -= 0.022
        path = [above]
        inv_bag = np.linalg.inv(bag)
        for first, last in ((goal, over), (over, front)):
            length = np.linalg.norm(last[:3, 3] - first[:3, 3])
            for fraction in np.linspace(0, 1, int(np.ceil(length / .005)) + 1)[1:]:
                target = first + fraction * (last - first)
                q = self.ik(path[-1], target @ inv_bag)
                if np.max(abs(q - path[-1])) > .13:
                    raise ValueError("raised alignment changed IK branch")
                path.append(q)
            if last is over:
                over_index = len(path) - 1
        deck = self.req["scene"]["deck_z_m"]

        def bottom(q):
            return pouch_bottom(self.fk("right", q, TIP) @ bag) - deck

        for q in dense(path, spacing=.008):
            if not self.valid("right", q, bag):
                raise ValueError("raised alignment collision " + self.failure)
        crossing = min(bottom(q) for q in dense(path[over_index:], spacing=.008))
        if crossing < bottom(above) + .044 + rise - .003:
            raise ValueError("pouch did not clear the raised crossing")
        return np.array(path[::-1]), dict(rise_m=rise, crossing_gap_mm=round(1000 * crossing, 2),
                                           over_index=len(path) - 1 - over_index)

    def transfer(self, *, start=None, verify_exit=None, connect=None, tip_from_bag=None, grip_yaw=None,
                 rise_m=0., verify_carry=None):
        if self.req.get("grasp_test"):
            from active.pouch import pouch_hits_shelf

        record = self.record()
        if connect is None:
            connect = self.plan
        steps = {s["name"]: s for s in record["segments"]}
        initial_lift = start is None
        if initial_lift:
            start = np.array(steps["lift"]["q"][-1])
        # Only the first lift forecast uses the demonstration. Subsequent solves
        # start at measured feedback, including after arrival above the shelf.
        reference = None
        if self.req.get("active") and verify_exit is not None and initial_lift:
            reference = np.asarray(steps["carry"]["q"], dtype=float)
        if tip_from_bag is None:
            tip_from_bag = np.linalg.solve(
                np.array(record["precision"]["pickup"]),
                pose(record["feed_rotation"], record["feed_center_m"]),
            )
        seed = np.array(steps["seat"]["q"][-1])
        failures = []
        if not self.valid("right", start, tip_from_bag):
            return dict(hold=["post-lift collision " + self.failure])
        if reference is not None:
            from active.worker import follow_knots

            if (reference.ndim != 2 or reference.shape[1:] != (7,) or len(reference) < 2
                    or not np.isfinite(reference).all()
                    or not np.allclose(reference[0], start, atol=1e-6, rtol=0)):
                return dict(hold=["recorded carry does not start at lift"])
            b3 = self.req["scene"].get("fixture") == "x9-b3-037"
            if b3:
                reference = b3_approach(self, reference)
            # A moved shelf or a previous pouch may occupy the old end of
            # carry. Join the new standoff from the last usable taught knot.
            keep = len(reference)
            while keep > 1 and not self.valid("right", reference[keep - 1], tip_from_bag):
                keep -= 1
            if keep < 2:
                return dict(hold=["no usable recorded carry"])
            try:
                raised_knots = []
                prefix, repairs = follow_knots(self, start, reference[1:keep], tip_from_bag,
                                              raised_knots=raised_knots)
            except ValueError as exc:
                return dict(hold=["recorded carry: " + str(exc)])
        fallback = None
        angles = (
            (0.12, -0.18), (0.21, -0.18), (0.24, -0.10), (0.21, -0.10),
            (0.12, -0.10), (0.24, 0.0), (0.12, 0.0), (0.0, 0.0),
        )
        # Near full elbow extension a small change of yaw can restore reach
        # without changing the measured lane, shelf gap or IK tolerances.
        if verify_exit is not None:
            angles += ((0.24, -0.24), (0.21, -0.24))
        if grip_yaw is not None:
            # Preserve the measured jaw heading when the wrist turns the pouch upright.
            # Let the upper edge lean toward the rear support at a reachable slot.
            angles = tuple((tilt, grip_yaw + turn) for turn in (0., .12, -.12, .25, -.25)
                           for tilt in (.21, .12, .24))
        if self.req["scene"].get("fixture") == "x9-b3-037":
            # Face down the free lane. The demonstration's old yaw points at
            # the neighbouring can, even after matching the true jaw plane.
            if grip_yaw is not None:
                angles = ((.21, -.24), (.18, -.26), (.16, -.28), (.12, -.30), (.12, -.33),
                          (.12, -.26), (.17, -.22), (.21, -.18), (.12, -.18))
            else:
                angles = ((.21, -.18), (.12, -.18), (.21, -.10), (.12, -.10), (.24, -.10))
            # Prefer an upright release farther behind the rail. Retain the
            # yaw needed for a checked descent and straight gripper withdrawal.
            angles = ((-.015, -.09), (0., -.09), (0., -.07), (-.020, -.13),
                      (.025, -.11), (.055, -.235), (.04, -.235)) + angles
            grip_yaw = None
        slots = self.req["slots"]
        if self.req["scene"].get("fixture") == "x9-b3-037":
            # Allow the measured grip to settle before the final press.
            # Stay near a checked, upright approach rather than spending
            # the online planning budget at the deepest edge of the lane.
            target_x = self.req["scene"]["occupied_front_m"] - (.055 if initial_lift else .060)
            slots = sorted(slots, key=lambda s: abs(s[0] - target_x))
        candidates = deque((slot, tilt, yaw, 4, None) for slot in slots for tilt, yaw in angles)
        cells = {tuple(pair) for pair in self.req.get("deck_cells", [])}
        while candidates:
            slot, tilt, yaw, divisions, repair = candidates.popleft()
            goal = pose(Rotation.from_euler("zy", [yaw, tilt]).as_matrix(), slot)
            if not self.supported_pose(goal, cells):
                continue
            # Keep the entire provisional bag envelope above the measured deck.
            goal[2, 3] += 0.020
            pre = goal.copy()
            standoff = .053 if self.req["scene"].get("fixture") == "x9-b3-037" else .022
            pre[:3, 3] += [-standoff, 0, .044]
            try:
                end = self.ik(seed, goal @ np.linalg.inv(tip_from_bag))
                if not self.valid("right", end, tip_from_bag):
                    raise ValueError("alignment collision " + self.failure)
                descent = self.seating(end, tip_from_bag, goal, steps=divisions)
                if verify_exit is not None and "hold" in descent:
                    reason = descent["hold"][0]
                    # Defer finer sampling until ordinary approaches are exhausted.
                    # Only subdivide a large local step once. Keep the same step cap.
                    if divisions == 4 and reason == "local IK branch changed":
                        candidates.append((slot, tilt, yaw, 8, None))
                    elif repair is None and "recoverable_ik" in descent:
                        fitted = self.fit_angles(end, tip_from_bag, slot, tilt, yaw, grip_yaw=grip_yaw)
                        info = dict(initial=descent["recoverable_ik"], tilt_rad=tilt, yaw_rad=yaw)
                        candidates.appendleft((slot, *fitted, 8, info))
                    raise ValueError("descent " + reason)
                if rise_m:
                    lowering, crossing = self.raised_alignment(end, goal, tip_from_bag, rise_m)
                    high = lowering[0]
                else:
                    high = self.ik(end, pre @ np.linalg.inv(tip_from_bag))
                if reference is None:
                    path = connect("right", start, high, tip_from_bag)
                else:
                    tail = connect("right", prefix[-1], high, tip_from_bag)
                    path = np.vstack((prefix, tail[1:]))
                    if np.linalg.norm(np.diff(path, axis=0), axis=1).sum() > 6.0:
                        raise ValueError("excessive recorded carry adjustment")
                if not rise_m:
                    lowering = connect("right", high, end, tip_from_bag)
                    if np.sum(np.linalg.norm(np.diff(lowering, axis=0), axis=1)) > 1.1:
                        raise ValueError("excessive final alignment movement")
                if verify_carry is not None:
                    path, carry_repairs = verify_carry(path)
                result = dict(
                    slot_m=slot,
                    tilt_rad=tilt,
                    yaw_rad=yaw,
                    carry=path.tolist(),
                    approach=lowering.tolist(),
                    target_bag_pose=goal.tolist(),
                    start="assisted pickup nominal lift endpoint" if initial_lift else "measured right arm",
                    ends_before_contact=True,
                    release=False,
                )
                if rise_m:
                    result["raised_crossing"] = crossing
                if verify_carry is not None and carry_repairs:
                    result["repaired_spans"] = carry_repairs
                if reference is not None:
                    result["carry_reference"] = dict(packet=1, knots=len(reference),
                                                     kept=keep - sum(b - a for a, b in repairs),
                                                     repaired_spans=repairs, tail_segments=len(tail)-1)
                    if b3:
                        result["carry_reference"]["profile"] = "x9-b3-037"
                        result["carry_reference"]["adapted_knots"] = list(range(11, 22))
                    if raised_knots:
                        result["carry_reference"]["raised_knots"] = raised_knots
                result["final_descent"] = descent
                if verify_exit is not None:
                    seat = np.array(descent["waypoints"][-1])
                    result.update(verify_exit(seat, tip_from_bag))
                    result["rejected_candidates"] = failures.copy()
                    if repair is not None:
                        result["placement_adjustment"] = repair
                comparison = {}
                for factor in (1, 3, 4):
                    comparison[str(factor)] = round(
                        timing(path, 0.035 * 5.8 * factor) + timing(lowering, 0.070), 3
                    )
                result["simulated_seconds_by_carry_velocity_multiplier"] = comparison
            except ValueError as exc:
                reason = str(exc)
                if verify_exit is not None:
                    reason = f"x={slot[0]:.4f}, tilt={tilt:.2f}, yaw={yaw:.2f}, n={divisions}: {reason}"
                failures.append(reason)
                if self.req.get("grasp_test") and not rise_m and pouch_hits_shelf(exc):
                    return dict(hold=[reason])
                continue
            if "hold" in result["final_descent"]:
                if fallback is None:
                    fallback = result
                continue
            if self.req.get("challenge"):
                result["challenge"] = self.challenge(result, tip_from_bag)
            return result
        if fallback is not None:
            if self.req.get("challenge"):
                fallback["challenge"] = self.challenge(fallback, tip_from_bag)
            return fallback
        return dict(hold=list(dict.fromkeys(failures)) or ["no supported placement candidate"])


def sequence(task):
    """Offline forecast. A fresh raised observation replaces the hypothetical endpoint."""
    if task.req.get("lift_only"):
        view = task.view()
        return dict(
            motion_authority=False,
            planner="MoveIt OMPL RRTConnect",
            left_view=view,
            stages=["left_view", "observe_again"],
            observation_after_lift_required="path" in view,
            state_checks=task.count,
        )
    if task.req.get("active") and task.req.get("support_recovery"):
        from active.recovery import check_sweep

        try:
            check_sweep(task, [task.req["measured_joints"][k] for k in JOINTS],
                        [task.req["joints"][k] for k in JOINTS])
        except ValueError as exc:
            return dict(motion_authority=False, left_view={"hold": [str(exc)]}, state_checks=task.count)
    if task.req.get("measured_raised_view"):
        view = {
            "mode": "observed after lift",
            "hand_lift_m": task.req["measured_raised_view"]["hand_lift_m"],
        }
        if "raised_target_ray" in task.req:
            alignment = task.align()
            view["alignment"] = alignment
            if "hold" in alignment:
                view["hold"] = alignment["hold"]
    else:
        view = task.view()
    result = dict(
        motion_authority=False,
        planner="MoveIt OMPL RRTConnect",
        left_view=view,
        stages=["left_view", "observe_again", "assisted_pickup", "right_transfer"],
        observation_after_lift_required="path" in view,
    )
    if "hold" in view:
        if task.req.get("active") and view["hold"] in (
            ["start collision " + BASE + "/wrist_camera"],
            ["start collision wrist_camera/" + BASE],
        ):
            hint = task.support_hint()
            if hint is not None:
                view["support_hint"] = hint
        result.update(
            assisted_pickup={"checked": [], "hold": ["left view unavailable"]},
            right_transfer={"hold": ["left view unavailable"]},
        )
    else:
        if "path" in view:
            task.q.update(zip(ARM["left"], view["path"][-1]))
        result["left_for_right_planning"] = {n: task.q[n] for n in ARM["left"]}
        result["assisted_pickup"] = task.pickup()
        if "hold" in result["assisted_pickup"]:
            result["right_transfer"] = {"hold": ["pickup geometry failed"]}
        elif task.req.get("active"):
            from active.worker import forecast_transfer

            rest = [task.req["joints"][n] for n in JOINTS]
            result["right_transfer"] = forecast_transfer(task, rest)
        else:
            result["right_transfer"] = task.transfer()
    result["state_checks"] = task.count
    return result


def main():
    if os.environ.get("ROS_DOMAIN_ID") != "189" or os.environ.get("ROS_LOCALHOST_ONLY") != "1":
        raise RuntimeError("planning requires private loopback domain 189")
    import rclpy

    rclpy.init()
    node = rclpy.create_node("single_pouch_planning_check")
    try:
        task = Planning(node, json.loads(Path("/scan/request.json").read_text()))
        result = sequence(task)
        print("PLAN_RESULT " + json.dumps(result, allow_nan=False), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
