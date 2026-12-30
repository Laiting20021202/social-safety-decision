"""Replay the original seven-band pouch skin with no physics prims."""

import sys
from pathlib import Path

import numpy as np
from pxr import Sdf, UsdGeom, UsdShade

SOURCE = Path(__file__).resolve().parents[2] / "three_bag_imitation"
sys.path.insert(0, str(SOURCE / "thin_pouch"))
try:
    import fish_display
    import fish_geometry
    import laminate_body
    from semirigid_pouch import exterior, sample_material
finally:
    sys.path.pop(0)


def _material(stage, name, photo=None):
    # Equivalent to isaac_trial.surface and its matte reverse. Importing
    # isaac_trial directly would initialize another SimulationApp.
    path = "/World/Materials/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    color = shader.CreateInput("diffuseColor", types.Color3f)
    if photo is None:
        color.Set((0.76, 0.71, 0.61))
    else:
        shader.CreateInput("roughness", types.Float).Set(0.57)
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", types.Token).Set("st")
        texture = UsdShade.Shader.Define(stage, path + "/Photo")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", types.Asset).Set(Sdf.AssetPath(str(photo)))
        texture.CreateInput("st", types.Float2).ConnectToSource(
            reader.CreateOutput("result", types.Float2)
        )
        color.ConnectToSource(texture.CreateOutput("rgb", types.Float3))
    mat.CreateSurfaceOutput().ConnectToSource(
        shader.CreateOutput("surface", types.Token)
    )


class _Film:
    # This method only needs the undeformed skin, interpolation weights and
    # USD mesh. The band positions and orientations come from the recording.
    update_visual = laminate_body.Laminate.update_visual

    def __init__(self, stage, seed):
        self.spec = sample_material(seed)
        self.rest = exterior(self.spec)[0]
        self.skin_weight = np.clip(
            (self.rest[:, 2] - laminate_body.CENTRES[0]) / laminate_body.LENGTH,
            0,
            laminate_body.BANDS - 1,
        )
        self.root = "/World/Pouch1"
        UsdGeom.Xform.Define(stage, self.root)
        self.mesh = fish_display.visual(stage, self.root + "/Film")
        p = np.zeros((laminate_body.BANDS, 3))
        p[:, 2] = laminate_body.CENTRES
        self.update_visual(p, np.tile(np.eye(3), (laminate_body.BANDS, 1, 1)))


def new_skin(stage, seed=230):
    """Call update_visual(ps, Rs) with world positions (7,3) and rotations (7,3,3)."""
    image = (SOURCE / fish_geometry.PHOTO).resolve(strict=True)
    _material(stage, "PrintedFilm", image)
    _material(stage, "ReverseFilm")
    return _Film(stage, seed)
