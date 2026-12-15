"""Evaluate two poses from the Drive animation archive for the X9 aisle."""

from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel, Vt
from scipy.spatial.transform import Rotation

from x9_skin import normals, surface


def shopper(stage, source, name, clip, frame, position, turn, jacket):
    actor = Usd.Stage.Open(str(source / (name + "_anim.usd")))
    root = next(UsdSkel.Root(p) for p in actor.Traverse() if p.IsA(UsdSkel.Root))
    rig = next(UsdSkel.Skeleton(p) for p in actor.Traverse() if p.IsA(UsdSkel.Skeleton))
    mesh = next(UsdGeom.Mesh(p) for p in actor.Traverse() if p.IsA(UsdGeom.Mesh))
    track = next(p for p in actor.Traverse() if p.GetName() == clip)
    UsdSkel.BindingAPI.Apply(rig.GetPrim()).CreateAnimationSourceRel().SetTargets([track.GetPath()])
    cache = UsdSkel.Cache()
    cache.Populate(root, Usd.PrimDefaultPredicate)
    skeleton = cache.GetSkelQuery(rig)
    skin = cache.GetSkinningQuery(mesh.GetPrim())
    points = mesh.GetPointsAttr().Get()
    if not skin.ComputeSkinnedPoints(skeleton.ComputeSkinningTransforms(frame), points, frame):
        raise ValueError(f"Cannot evaluate {name} at {frame}")
    xyz = Rotation.from_euler("z", turn, degrees=True).apply(np.asarray(points) * .01)
    xyz[:, :2] += position - (xyz[:, :2].max(0) + xyz[:, :2].min(0)) / 2
    xyz[:, 2] -= xyz[:, 2].min()
    # Fall back to joint-based garment colors for an animation-only archive.
    height = xyz[:, 2] / xyz[:, 2].max()
    colors = np.tile(jacket, (len(points), 1)).astype("f4")
    colors[height < .52] = [.038, .056, .080]
    idx, weights = skin.ComputeJointInfluences()
    joints = [str(j) for j in skeleton.GetJointOrder()]
    exposed = np.array([any(k in j for k in ("_Hand", "Head", "Neck")) for j in joints])
    mask = (exposed[np.asarray(idx)] * np.asarray(weights)).reshape(len(points), -1).sum(1)
    colors[mask > .35] = [.53, .30, .19]
    colors[height > .955] = [.024, .017, .013]
    colors[height < .057] = [.11, .096, .084]
    dest = UsdGeom.Mesh.Define(stage, "/Shoppers/" + name)
    dest.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz.astype("f4")))
    dest.CreateFaceVertexCountsAttr(mesh.GetFaceVertexCountsAttr().Get())
    dest.CreateFaceVertexIndicesAttr(mesh.GetFaceVertexIndicesAttr().Get())
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    dest.CreateNormalsAttr(normals(xyz, faces))
    texture = "02_kun.png" if name == "Kun" else "AAA_bake.png"
    surface(dest, mesh, colors, Path(stage.GetRootLayer().realPath).parent / texture)
    print(name, clip, frame, xyz.min(0), xyz.max(0))


def prepare(source, output):
    stage = Usd.Stage.CreateNew(str(output))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Shoppers").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, "Z")
    shopper(stage, source, "Kun", "Scene_02", 0, [-.64, 1.73], -32., [.043, .105, .12])
    shopper(stage, source, "AAA", "Scene_04", 140, [-.025, 2.60], -4., [.235, .061, .052])
    stage.GetRootLayer().Save()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sim3d.aisle_motion import bake
    for name in ("Kun", "AAA"):
        bake(source, name, output.parent)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
