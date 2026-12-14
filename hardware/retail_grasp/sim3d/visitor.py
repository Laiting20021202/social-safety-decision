"""Animated LibHand with finger collision proxies, for Isaac Sim only."""

from itertools import pairwise
from pathlib import Path

import numpy as np
from pxr import Gf, UsdGeom, UsdPhysics, Vt

PARK = np.array([0.31, 0.59, 0.355])
APPROACH_S = 1.06
REACHES = np.array(
    [[0.31, -0.035, 0.345], [0.315, -0.050, 0.325], [0.305, -0.029, 0.355]]
)
ORIENTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def reach_pose(t, scenario):
    """Minimum-jerk reach, brief inspection and a higher return arc."""
    def ease(u):
        u = np.clip(u, 0.0, 1.0)
        return u**3 * (10 + u * (-15 + 6 * u))

    approach = ease(t / APPROACH_S)
    retreat = ease((t - 2.36) / 1.19)
    amount = approach - retreat
    arc = 4 * amount * (1 - amount)
    target = {
        "deep-reach": np.array([0.237, -0.069, 0.283]),
        "outside-reach": np.array([0.345, 0.215, 0.285]),
        "shelf-reach": np.array([0.295, -0.069, 0.285]),
    }.get(scenario, REACHES[0])
    wrist = PARK + amount * (target - PARK)
    wrist += arc * np.array([0.032 - 0.048 * retreat, 0, 0.046 + 0.038 * retreat])
    angles = amount * np.array([5.0, -13.0, 6.0]) + arc * np.array([4.0, 5.0, -6.0])
    flex = 0.14 * amount + 0.42 * (ease((t - 0.78) / 0.6) - ease((t - 2.12) / 0.7))
    return wrist, angles, float(flex)


class Visitor:
    def __init__(self, trial, hz, output):
        from libhand_scene import make_hand

        self.start = None
        self.tick = 0
        self.part = -1
        self.hz = hz
        self.data = np.load("/hand-rig.npz")
        self.stage = trial.world.stage
        self.camera_hand = make_hand(
            self.stage,
            Path("/curl/assets/libhand"),
            output / "visitor-materials",
            0.052,
            ORIENTATION,
            PARK,
        )
        self.mesh = UsdGeom.Mesh.Get(self.stage, "/World/VisitorHand/Skin")
        self.mesh.GetPrim().RemoveAPI(UsdPhysics.CollisionAPI)
        self.mesh.GetPrim().RemoveAPI(UsdPhysics.MeshCollisionAPI)
        self.capsules = []
        for i in range(self.data["colliders"].shape[1]):
            part = UsdGeom.Capsule.Define(
                self.stage, f"/World/VisitorHand/Phalanx{i:02d}"
            )
            part.CreateAxisAttr("Z")
            part.CreatePurposeAttr("guide")
            UsdPhysics.CollisionAPI.Apply(part.GetPrim())
            self.capsules.append((part, part.AddTranslateOp(), part.AddOrientOp()))
        self.positions = self.data["positions"] @ ORIENTATION.T
        self.normals = self.data["normals"] @ ORIENTATION.T
        self.colliders = self.data["colliders"]
        self.mode = "parked"
        self.cycle = 0
        self.events = []
        self.pose(PARK, 0.0)
        self.prev_flex = 0.0

    def pose(self, position, flex):
        self.camera_hand.Set(Gf.Vec3d(*position))
        j = min(7, int(flex * 8))
        a = flex * 8 - j
        self.mesh.GetPointsAttr().Set(
            Vt.Vec3fArray.FromNumpy(
                ((1 - a) * self.positions[j] + a * self.positions[j + 1]).astype("f4")
            )
        )
        n = (1 - a) * self.normals[j] + a * self.normals[j + 1]
        self.mesh.GetNormalsAttr().Set(
            Vt.Vec3fArray.FromNumpy(
                (n / np.maximum(1e-7, np.linalg.norm(n, axis=1)[:, None])).astype("f4")
            )
        )
        row = (1 - a) * self.colliders[j] + a * self.colliders[j + 1]
        centers = row[:, :3] @ ORIENTATION.T
        dirs = row[:, 3:6] @ ORIENTATION.T
        for (part, translate, orient), center, direction, dims in zip(
            self.capsules, centers, dirs, row[:, 6:]
        ):
            direction = direction / np.linalg.norm(direction)
            q = np.r_[np.cross([0.0, 0.0, 1.0], direction), 1.0 + direction[2]]
            if np.linalg.norm(q) < 1e-8:
                q = np.array([1.0, 0.0, 0.0, 0.0])
            x, y, z, w = q / np.linalg.norm(q)
            translate.Set(Gf.Vec3d(*center))
            orient.Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
            part.GetRadiusAttr().Set(float(dims[0]))
            part.GetHeightAttr().Set(float(dims[1]))

    def natural_reach(self, tick, *, scenario):
        if self.start is None:
            return
        t = (tick - self.start) / self.hz
        position, angles, flex = reach_pose(t, scenario)
        if not hasattr(self, "orientation"):
            root = self.camera_hand.GetAttr().GetPrim()
            self.orientation = UsdGeom.Xformable(root).AddRotateXYZOp()
        self.orientation.Set(Gf.Vec3f(*map(float, angles)))
        self.pose(position, flex)
        self.mode = "reaching" if t < 3.55 else "clear"
        self.cycle = 1
        if self.mode == "clear":
            self.start = None

    def step(self, tick):
        self.tick = tick
        if self.start is None or tick % 4:
            return
        elapsed = (tick - self.start) / self.hz
        cycle = int(elapsed / 1.50)
        if cycle >= len(REACHES):
            self.mode = "clear"
            self.cycle = len(REACHES)
            self.pose(PARK, 0.0)
            self.start = None
            return
        phase = elapsed - cycle * 1.50
        reach = np.clip(phase / 0.47, 0.0, 1.0) * np.clip(
            (1.37 - phase) / 0.44, 0.0, 1.0
        )
        reach = reach**2 * (3 - 2 * reach)
        angle = reach * (0.25 + 0.72 * (0.5 + 0.5 * np.sin(15 * phase + cycle * 1.1)))
        self.mode = "reaching" if reach > 0.01 else "parked"
        self.cycle = cycle + 1
        self.prev_flex = float(angle)
        self.pose(PARK + (REACHES[cycle] - PARK) * reach, angle)


class VisitorTask(Visitor):
    """Perform a scripted pick, carry and place with a collision-active prop."""

    offset = np.array([-0.068, 0.006, 0.020]) @ ORIENTATION.T
    pickup = np.array([0.31, 0.155, 0.33])
    across = np.array([0.31, -0.035, 0.345])
    drop = np.array([0.38, 0.215, 0.33])
    lifted = np.array([0.0, 0.0, 0.074])

    def __init__(self, trial, hz, output):
        from isaacsim.core.api.objects import FixedCuboid, FixedCylinder

        super().__init__(trial, hz, output)
        self.completed = False
        for i, wrist in enumerate((self.pickup, self.drop)):
            center = wrist + self.offset - [0.0, 0.0, 0.065]
            FixedCuboid(
                prim_path=f"/World/VisitorItemStand{i}",
                name=f"visitor_stand_{i}",
                position=center,
                scale=np.array([0.078, 0.078, 0.080]),
                color=np.array([0.19, 0.23, 0.27]),
                size=1.0,
            )
        center = self.pickup + self.offset
        self.item = FixedCylinder(
            prim_path="/World/VisitorItem",
            name="visitor_carried_cup",
            position=center,
            radius=0.024,
            height=0.050,
            color=np.array([0.04, 0.66, 0.58]),
        )
        self.item.initialize()
        self.sequence = [
            (0.0, PARK, 0.0, "reach"),
            (0.75, self.pickup, 0.0, "close"),
            (1.20, self.pickup, 0.86, "lift"),
            (1.75, self.pickup + self.lifted, 0.86, "carry_into_corridor"),
            (2.45, self.across, 0.86, "carry_out_of_corridor"),
            (3.22, self.drop + self.lifted, 0.86, "lower"),
            (3.65, self.drop, 0.86, "release"),
            (4.02, self.drop, 0.0, "retract"),
            (4.65, PARK, 0.0, "complete"),
        ]

    def step(self, tick):
        if self.start is None or tick % 4:
            return
        t = (tick - self.start) / self.hz
        for left, right in pairwise(self.sequence):
            if t >= right[0]:
                continue
            first, a, grip_a, phase = left
            last, b, grip_b, _ = right
            s = np.clip((t - first) / (last - first), 0.0, 1.0)
            s = s * s * (3 - 2 * s)
            wrist = a + s * (b - a)
            self.pose(wrist, grip_a + s * (grip_b - grip_a))
            if 1.20 <= t < 3.65:
                self.item.set_world_pose(position=wrist + self.offset)
            elif t >= 3.65:
                self.item.set_world_pose(position=self.drop + self.offset)
            self.record(phase, tick, wrist)
            return
        self.pose(PARK, 0.0)
        self.record("complete", tick, PARK)
        self.completed, self.cycle, self.start = True, 1, None

    def record(self, phase, tick, wrist):
        if self.mode != phase:
            self.events.append(
                {"phase": phase, "tick": tick, "wrist_m": wrist.tolist()}
            )
        self.mode = phase
