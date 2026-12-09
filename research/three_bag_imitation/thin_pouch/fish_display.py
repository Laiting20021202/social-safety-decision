"""Print topology shared with the lab pouch. Materials are authored by the scene."""

from functools import lru_cache
import numpy as np
from pxr import Sdf, UsdGeom, UsdShade, Vt
from fish_geometry import shell

shape = lru_cache(maxsize=1)(shell)


def materials(stage):
    return (
        UsdShade.Material.Get(stage, "/World/Materials/PrintedFilm"),
        UsdShade.Material.Get(stage, "/World/Materials/ReverseFilm"),
    )


def visual(stage, path):
    points, faces, nfront, uv, _, _ = shape()
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(
        Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32))
    )
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(faces.flatten().astype(np.int32))
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(False)
    coords = np.zeros((3 * len(faces), 2), np.float32)
    coords[: len(uv)] = uv
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(Vt.Vec2fArray.FromNumpy(coords))
    front, reverse = materials(stage)
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.Bind(reverse)
    subset = binding.CreateMaterialBindSubset(
        "printed", Vt.IntArray.FromNumpy(np.arange(nfront, dtype=np.int32))
    )
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(front)
    return mesh
