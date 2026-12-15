"""X9 B3 shelf and direct-mounted OpenArm in the V10 base frame."""

import cv2
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from shoulder import APERTURE_MM, EYE, FOCAL_MM, TARGET
from sim3d.x9_survey import RACK_FRONT


def install(stage):
    root = "/World/Store"
    store = UsdGeom.Xform.Define(stage, root)
    for group in ("X9", "Environment"):
        ref = stage.DefinePrim(root + "/" + group)
        ref.GetReferences().AddReference("/x9/main_with_colliders.usd", "/World/" + group)
    rack = stage.GetPrimAtPath(root + "/X9/B/B3/B3_shelf/A2_rack_S_037_Cube_003_Dupli_3")
    if not rack or not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(rack)):
        raise ValueError("Expected the October X9 B3 collision mesh")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    bounds = cache.ComputeWorldBound(rack).ComputeAlignedRange()
    # +X goes into the rack. TidyBot's top is the V10 mounting plane (z=0).
    floor = -.4698
    y = -.056
    store.AddTranslateOp().Set(Gf.Vec3d(RACK_FRONT - bounds.GetMin()[0], y - bounds.GetMidpoint()[1] - .140, floor))
    deck = bounds.GetMax()[2] + floor
    stage.DefinePrim(root + "/Stock").GetReferences().AddReference("/x9/products.usdc")
    floor_prim = UsdGeom.Cube.Get(stage, root + "/Environment/Floor")
    floor_prim.MakeVisible()
    floor_prim.CreateDisplayColorAttr([(.53, .52, .48)])
    for name in ("Wall_XMin", "Wall_XMax", "Wall_YMin", "Wall_YMax"):
        wall = UsdGeom.Cube.Get(stage, root + "/Environment/" + name)
        wall.MakeVisible()
        wall.CreateDisplayColorAttr([(.73, .75, .72)])

    # Reference only the chassis visual, excluding the other arm and its control graph.
    chassis = UsdGeom.Xform.Define(stage, "/World/TidyBot")
    chassis.AddTranslateOp().Set((-.4566, .06523, floor+.17))
    chassis.GetPrim().GetReferences().AddReference("/tidy/payloads/instances.usda", "/Instances/Kinova")
    for i, x in enumerate((-.355, .055)):
        for j, side in enumerate((-.197, .197)):
            wheel = UsdGeom.Cylinder.Define(stage, f"/World/Caster{i}{j}")
            wheel.CreateAxisAttr("Y")
            wheel.CreateRadiusAttr(.081)
            wheel.CreateHeightAttr(.061)
            wheel.AddTranslateOp().Set((x, side, floor+.081))
            wheel.CreateDisplayColorAttr([(.03, .035, .04)])
    people = UsdGeom.Xform.Define(stage, "/World/AisleShoppers")
    people.GetPrim().GetReferences().AddReference("/x9/aisle_shoppers.usdc")
    people.AddTranslateOp().Set((0., 0., floor))
    return y, deck


def stock(stage, y, deck):
    from fish_display import shape, visual
    # One existing line of the same SKU on the native shelf. Its front face is
    # reobserved during calibration. Neither position nor depth goes onto ROS.
    bottom = shape()[0][:, 2].min()
    for index, x in enumerate((.369, .406, .443)):
        mesh = visual(stage, f"/World/ShelfPouch{index}")
        mesh.AddTranslateOp().Set((x, y, deck-float(bottom)))
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")


class Overview:
    """Third-person recorder. The station has access only to the two onboard cameras."""

    def __init__(self, out, *, shoulder=False):
        from isaacsim.sensors.camera import Camera
        from scipy.spatial.transform import Rotation
        self.folder = out / ("shoulder" if shoulder else "overview")
        self.folder.mkdir(exist_ok=True)
        path = "/World/ShoulderView" if shoulder else "/World/Overview"
        self.camera = Camera(path, resolution=(960, 540))
        self.camera.initialize()
        lens = UsdGeom.Camera(self.camera.prim)
        lens.CreateFocalLengthAttr(20.)
        lens.CreateHorizontalApertureAttr(36.)
        lens.CreateVerticalApertureAttr(20.25)
        lens.CreateClippingRangeAttr((.03, 22.))
        eye = np.array([-.55, -1.49, .78])
        target = np.array([.005, .16, .21])
        if shoulder:
            # Separate recording camera. Never publish this view as a sensor.
            eye, target = EYE, TARGET
            lens.CreateHorizontalApertureAttr(APERTURE_MM)
            lens.CreateFocalLengthAttr(FOCAL_MM)
        rotation = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
        q = Rotation.from_matrix(np.array(rotation)[:3, :3].T).as_quat()
        self.camera.set_world_pose(position=eye, orientation=q[[3, 0, 1, 2]], camera_axes="usd")
        self.last = 0

    def capture(self, stamp):
        ns = stamp.sec * 10**9 + stamp.nanosec
        if ns-self.last < 90_000_000:
            return
        rgba = self.camera.get_rgba()
        if rgba is not None and rgba.shape == (540, 960, 4):
            cv2.imwrite(str(self.folder / f"{ns}.jpg"), rgba[:, :, 2::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.last = ns
