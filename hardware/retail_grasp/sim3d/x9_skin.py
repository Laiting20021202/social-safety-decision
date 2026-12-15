"""Retain the supplied X9 character geometry, UVs and smooth skin shading."""

from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, UsdShade, Vt


def normals(xyz, faces):
    a, b, c = xyz[faces].transpose(1, 0, 2)
    area = np.cross(b-a, c-a)
    unit = np.column_stack([np.bincount(faces.ravel(), weights=np.repeat(v, 3), minlength=len(xyz))
                            for v in area.T])
    unit /= np.maximum(1.e-10, np.linalg.norm(unit, axis=1, keepdims=True))
    return Vt.Vec3fArray.FromNumpy(unit.astype("f4"))


def surface(mesh, source, colors, texture):
    """Use each actor's own diffuse map when its original external package is available."""
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    uv = UsdGeom.PrimvarsAPI(source).GetPrimvar("st")
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", uv.GetTypeName(), uv.GetInterpolation()).Set(uv.ComputeFlattened())
    if not texture.is_file():
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(colors.astype("f4")))
        return
    stage = mesh.GetPrim().GetStage()
    path = str(mesh.GetPath()) + "/Look"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path+"/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.72)
    reader = UsdShade.Shader.Define(stage, path+"/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    bitmap = UsdShade.Shader.Define(stage, path+"/Diffuse")
    bitmap.CreateIdAttr("UsdUVTexture")
    bitmap.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture) if texture.parent == Path("/x9") else "./"+texture.name))
    bitmap.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        bitmap.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
