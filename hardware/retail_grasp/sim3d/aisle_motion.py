"""Play the supplied shoppers' skinned walking cycles along the open aisles."""

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

from .x9_skin import normals


def bake(assets, name, output):
    """Save only source geometry needed by the older Isaac 4.5 USD reader."""
    source = Usd.Stage.Open(str(assets / (name + "_anim.usd")))
    def first(schema):
        return next(schema(p) for p in source.Traverse() if p.IsA(schema))
    root, rig, mesh = first(UsdSkel.Root), first(UsdSkel.Skeleton), first(UsdGeom.Mesh)
    clip = next(p for p in source.Traverse() if p.GetName() == "Scene_02")
    UsdSkel.BindingAPI.Apply(rig.GetPrim()).CreateAnimationSourceRel().SetTargets([clip.GetPath()])
    cache = UsdSkel.Cache()
    cache.Populate(root, Usd.PrimDefaultPredicate)
    pose, skin = cache.GetSkelQuery(rig), cache.GetSkinningQuery(mesh.GetPrim())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    # One full left/right stride. Remove the source root travel before
    # mapping each pose to the aisle. Close the seam in local coordinates.
    def sample(frame):
        points = mesh.GetPointsAttr().Get()
        if not skin.ComputeSkinnedPoints(pose.ComputeSkinningTransforms(frame), points, frame):
            raise ValueError("Invalid walking clip")
        xyz = np.asarray(points) * .01
        hip = np.asarray(pose.ComputeJointWorldTransforms(UsdGeom.XformCache(frame)))[1, 3, :2]
        xyz[:, :2] -= hip
        xyz[:, 2] -= xyz[:, 2].min()
        return xyz, hip
    first_pose, start = sample(48)
    final_pose, end = sample(126)
    stride = np.linalg.norm(end-start)
    poses = []
    for frame in range(48, 126, 6):
        xyz, _ = sample(frame)
        xyz += max(0., (frame - 108) / 18) * (first_pose - final_pose)
        xyz[:, 2] -= xyz[:, 2].min()
        poses.append(xyz)
    np.savez(output / (name+"_stride.npz"), points=np.array(poses), stride=stride, faces=faces)
class Walker:
    def __init__(self, stage, assets, name, center, radii, speed, phase):
        self.mesh = UsdGeom.Mesh.Get(stage, "/World/AisleShoppers/" + name)
        self.move = self.mesh.AddTranslateOp()
        self.turn = self.mesh.AddRotateZOp()
        with np.load(assets / (name+"_stride.npz"), allow_pickle=False) as data:
            faces = data["faces"]
            if not np.array_equal(faces.ravel(), self.mesh.GetFaceVertexIndicesAttr().Get()):
                raise ValueError("Walking clip and aisle mesh topology differ")
            self.stride = float(data["stride"])
            self.poses = [(xyz, np.asarray(normals(xyz, faces))) for xyz in data["points"]]
        theta = np.linspace(0, 2*np.pi, 513)
        self.route = np.array(center) + np.column_stack([np.cos(theta), np.sin(theta)]) * radii
        self.arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.route, axis=0), axis=1))]
        self.speed, self.phase, self.previous = speed, phase, -1.

    def update(self, elapsed):
        if 0 <= elapsed - self.previous < .055:
            return
        self.previous = elapsed
        travel = self.phase + self.speed*elapsed + .12*np.sin(.95*elapsed+self.phase)
        def at(offset):
            return np.array([np.interp((travel+offset) % self.arc[-1], self.arc, v) for v in self.route.T])
        x, y = at(0.)
        dx, dy = at(.09) - at(-.09)
        self.move.Set(Gf.Vec3d(x, y, 0.))
        self.turn.Set(float(np.degrees(np.arctan2(-dy, -dx))))
        step = (travel / self.stride % 1.) * len(self.poses)
        a, b = self.poses[int(step)], self.poses[(int(step)+1) % len(self.poses)]
        for attr, low, high in zip((self.mesh.GetPointsAttr(), self.mesh.GetNormalsAttr()), a, b):
            attr.Set(Vt.Vec3fArray.FromNumpy(low + (high-low)*np.float32(step-int(step))))


def shoppers(stage, assets):
    if not all((assets / (name+"_stride.npz")).exists() for name in ("Kun", "AAA")):
        return []
    return [Walker(stage, assets, "Kun", (-.365, 2.655), (.138, 1.02), .58, 1.85),
            Walker(stage, assets, "AAA", (1.59, 3.49), (1.20, .345), .71, 3.35)]
