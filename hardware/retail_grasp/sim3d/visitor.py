"""Animated LibHand with finger collision proxies, for Isaac Sim only."""

from pathlib import Path

import numpy as np
from libhand_scene import make_hand
from pxr import Gf, UsdGeom, UsdPhysics, Vt

PARK = np.array([0.31, 0.59, 0.355])
REACHES = np.array(
    [[0.31, -0.035, 0.345], [0.315, -0.050, 0.325], [0.305, -0.029, 0.355]]
)
ORIENTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


class Visitor:
    def __init__(self, trial, hz, output):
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
