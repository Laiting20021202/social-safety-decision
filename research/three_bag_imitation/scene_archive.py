"""Pack or independently reopen the editable Isaac trial scene with its dependencies."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils


def structure(stage):
    prims = list(
        Usd.PrimRange(stage.GetPrimAtPath("/World"), Usd.TraverseInstanceProxies())
    )
    return dict(
        meshes=sum(p.IsA(UsdGeom.Mesh) for p in prims),
        joints=sum(p.IsA(UsdPhysics.Joint) for p in prims),
        cameras=sorted(str(p.GetPath()) for p in prims if p.IsA(UsdGeom.Camera)),
        spring_folds=sum(
            p.IsA(UsdPhysics.RevoluteJoint) and p.GetName().startswith("Fold")
            for p in prims
        ),
        dynamic_bands=sum(
            p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName().startswith("Band")
            for p in prims
        ),
        initial_centers_m=[
            [
                round(float(v), 5)
                for v in UsdGeom.Xformable(
                    stage.GetPrimAtPath(f"/World/Pouch{i}/Band3")
                )
                .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                .ExtractTranslation()
            ]
            for i in (1, 2, 3)
        ],
        packets=[
            p.GetName() for p in prims if p.GetName() in ["Pouch1", "Pouch2", "Pouch3"]
        ],
    )


def pack(file, out, license_file):
    stage = Usd.Stage.Open(str(file))
    schema = structure(stage)
    feed, second, third = schema["initial_centers_m"]
    if (
        len(schema["packets"]) != 3
        or len(schema["cameras"]) < 4
        or schema["spring_folds"] != 18
        or schema["dynamic_bands"] != 21
        or not (
            -0.09 < feed[0] < 0.16
            and -0.50 < feed[1] < -0.15
            and 0.08 < feed[2] < 0.12
            and second[0] > 2.0
            and third[0] > 2.0
        )
    ):
        raise ValueError("Incomplete source stage")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        flat = stage.Flatten(False)
        dest = Usd.Stage.Open(flat)
        # The vendor robot uses constant-colour OmniPBR materials. Preserve the colours
        # in universal USD preview surfaces so USD viewers can open the package offline.
        for prim in list(dest.Traverse()):
            src = prim.GetAttribute("info:mdl:sourceAsset").Get()
            if not isinstance(src, Sdf.AssetPath) or src.path != "OmniPBR.mdl":
                continue
            shading = UsdShade.Shader(prim)
            mat = UsdShade.Material(prim.GetParent())
            shade = prim.GetAttribute(
                "inputs:diffuse_color_constant"
            ).Get() or Gf.Vec3f(0.28)
            for prop in prim.GetProperties():
                if "mdl:" in prop.GetName():
                    prim.RemoveProperty(prop.GetName())
            shading.CreateIdAttr("UsdPreviewSurface")
            prim.CreateAttribute(
                "info:implementationSource", Sdf.ValueTypeNames.Token
            ).Set("id")
            shading.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(shade)
            )
            for prop in mat.GetPrim().GetProperties():
                if prop.GetName().startswith("outputs:mdl:"):
                    mat.GetPrim().RemoveProperty(prop.GetName())
            mat.CreateSurfaceOutput().ConnectToSource(
                shading.ConnectableAPI(), "surface"
            )
        dest.SetDefaultPrim(dest.GetPrimAtPath("/World"))

        def texture(asset):
            f = Path(asset)
            if f.name not in ("wood.jpg", "cod_snack_reference.jpg") or not f.is_file():
                raise ValueError(f"Unbundled dependency {asset}")
            shutil.copy(f, folder / f.name)
            return "./" + f.name

        UsdUtils.ModifyAssetPaths(flat, texture)
        flat.Export(str(folder / "ThreeBagOpenArm.usdc"))
        shutil.copy(license_file, folder / "OpenArm-LICENSE.txt")
        (folder / "scene.json").write_text(json.dumps(schema, indent=2) + "\n")
        with ZipFile(out, "w", ZIP_DEFLATED, compresslevel=6) as z:
            for item in sorted(folder.iterdir()):
                z.write(item, item.name)


def verify(archive):
    with tempfile.TemporaryDirectory() as temp, ZipFile(archive) as z:
        folder = Path(temp)
        if z.testzip() or any(Path(n).name != n for n in z.namelist()):
            raise ValueError("Invalid scene archive")
        z.extractall(folder)
        file = folder / "ThreeBagOpenArm.usdc"
        stage = Usd.Stage.Open(str(file))
        expected = json.loads((folder / "scene.json").read_text())
        if structure(stage) != expected or not stage.GetDefaultPrim():
            raise ValueError("Scene graph differs after packaging")
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(file))
        if (
            unresolved
            or len(layers) != 1
            or {Path(x).name for x in assets} != {"wood.jpg", "cod_snack_reference.jpg"}
            or any(Path(x).resolve().parent != folder.resolve() for x in assets)
        ):
            raise ValueError(f"External dependencies {assets} {unresolved}")
        return dict(
            **expected,
            unresolved=[],
            archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pack", "verify"])
    p.add_argument("archive", type=Path)
    p.add_argument("--scene", type=Path)
    p.add_argument("--license", type=Path)
    a = p.parse_args()
    if a.mode == "pack":
        pack(a.scene, a.archive, a.license)
    else:
        print(json.dumps(verify(a.archive)))
