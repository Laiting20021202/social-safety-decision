"""Prepare the X9 shelf SKU layer in an ASCII namespace for Isaac Sim 4.5."""

import argparse
from pathlib import Path
import zipfile

import cv2
import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade


def material(target, bundle, folder, name, path):
    pixels = np.frombuffer(bundle.read(path.removeprefix("./")), np.uint8)
    image = cv2.imdecode(pixels, cv2.IMREAD_REDUCED_COLOR_4)
    texture = name + ".jpg"
    if not cv2.imwrite(str(folder / texture), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(texture)
    root = "/Stock/" + name
    mat = UsdShade.Material.Define(target, root)
    shader = UsdShade.Shader.Define(target, root + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    sampler = UsdShade.Shader.Define(target, root + "/Texture")
    sampler.CreateIdAttr("UsdUVTexture")
    sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + texture))
    reader = UsdShade.Shader.Define(target, root + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(sampler.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def products(source, folder):
    stage = Usd.Stage.Open(str(source))
    target = Usd.Stage.CreateNew(str(folder / "products.usdc"))
    target.SetDefaultPrim(UsdGeom.Xform.Define(target, "/Stock").GetPrim())
    UsdGeom.SetStageMetersPerUnit(target, 1.)
    UsdGeom.SetStageUpAxis(target, "Z")
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    materials = {}
    with zipfile.ZipFile(source) as bundle:
        for i, item in enumerate(stage.GetPrimAtPath("/World/product").GetChildren()):
            x, y, z = bounds.ComputeWorldBound(item).ComputeAlignedRange().GetMidpoint()
            if not (-.25 < y < 2.42 and .30 < x < 2.48 and 0 < z < 1.9):
                continue
            if 1.9 < x < 2.19 and (.66 < y < .96 or .43 < y < .51) and .67 < z < 1.09:
                continue
            prims = list(Usd.PrimRange(item))
            path = next(p.GetAttribute("inputs:file").Get().path for p in prims if p.HasAttribute("inputs:file"))
            if path not in materials:
                materials[path] = material(target, bundle, folder, f"Label{len(materials)}", path)
            for j, p in enumerate(prims):
                if not p.IsA(UsdGeom.Mesh):
                    continue
                original = UsdGeom.Mesh(p)
                mesh = UsdGeom.Mesh.Define(target, f"/Stock/Item{i}_{j}")
                transform = original.ComputeLocalToWorldTransform(0)
                if 1.9 < x < 2.19 and .52 < y < .66 and .67 < z < 1.09:
                    # Restock the neighbouring can on the other side of the open lane.
                    transform.SetTranslateOnly(transform.ExtractTranslation() + (.019, -.107, .003))
                mesh.AddTransformOp().Set(transform)
                mesh.CreatePointsAttr(original.GetPointsAttr().Get())
                mesh.CreateFaceVertexCountsAttr(original.GetFaceVertexCountsAttr().Get())
                mesh.CreateFaceVertexIndicesAttr(original.GetFaceVertexIndicesAttr().Get())
                mesh.CreateSubdivisionSchemeAttr("none")
                mesh.CreateDoubleSidedAttr(True)
                uv = UsdGeom.PrimvarsAPI(p).GetPrimvar("st")
                UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", uv.GetTypeName(), uv.GetInterpolation()).Set(uv.ComputeFlattened())
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[path])
    target.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    products(args.products, args.folder)
