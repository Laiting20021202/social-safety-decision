"""Build the measured workcell in Isaac. No simulated scene objects leave this module."""

import json
from pathlib import Path

import cv2
import numpy as np
from pxr import PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from active.pouch import reference_bounds

from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.api.robots import Robot
from isaacsim.core.utils.stage import add_reference_to_stage
from openarm_sim.isaac_scene import IsaacSceneBuilder
from soft_packet import Packet, CENTRES


def material(stage, name, image=None):
    path = "/World/Materials/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    color = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if image:
        tex = UsdShade.Shader.Define(stage, path + "/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(image))
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        color.ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        color.Set((.76, .71, .61))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def survey_surface(stage, chest, scene):
    # Build a metric triangle mesh from optical-axis depth. Fill only small holes.
    # The archived colour is a material on the workcell, never a ROS camera output.
    with np.load("/survey/data.npz", allow_pickle=False) as archive:
        raw = cv2.imdecode(archive["camera1_depth"], cv2.IMREAD_UNCHANGED) * .001
    gap, nearest = distance_transform_edt(raw <= 0, return_indices=True)
    z = np.where(gap <= 8, raw[tuple(nearest)], 0)[::2, ::2]
    h, w = raw.shape
    v, u = np.mgrid[:h:2, :w:2]
    k, pose = np.asarray(chest["K"]), np.asarray(chest["base_from_chest"])
    rays = np.stack([(u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1], np.ones_like(u)], axis=-1)
    # The stereo overlap omits both RGB margins. Extend the surveyed flat board
    # and its support table to their visible edges, leaving true depth jumps open.
    directions = rays @ pose[:3, :3].T
    board_z = (scene["board_x_m"]-pose[0, 3])/directions[..., 0]
    table_z = (.025-pose[2, 3])/directions[..., 2]
    board_y = pose[1, 3] + directions[..., 1]*board_z
    on_board = (board_y > -.31) & (board_y < .26) & (board_z < table_z)
    z = np.where(z > 0, z, np.where(on_board, board_z, table_z))
    pts = (rays * z[..., None]).reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
    ids = np.arange(z.size, dtype=np.int32).reshape(z.shape)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    tris = np.concatenate([np.stack(t, axis=-1).reshape(-1, 3) for t in [(a, c, b), (b, c, d)]])
    depths = z.ravel()[tris]
    tris = tris[(depths.min(axis=1) > .05) & (np.ptp(depths, axis=1) < .035)]
    mesh = UsdGeom.Mesh.Define(stage, "/World/SurveyedRoom")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tris.ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    uv = np.stack([(u+.5)/w, 1-(v+.5)/h], axis=-1).reshape(-1, 2).astype(np.float32)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(uv))
    scan = material(stage, "Workcell", "/survey/initial.jpg")
    shader = UsdShade.Shader.Get(stage, "/World/Materials/Workcell/Surface")
    texture = UsdShade.Shader.Get(stage, "/World/Materials/Workcell/Texture")
    shader.GetInput("diffuseColor").DisconnectSource()
    shader.GetInput("diffuseColor").Set((0., 0., 0.))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.)
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(scan)


def set_film_dimensions(print_scale):
    # This dedicated Isaac process has one SKU. The shared laminate builder
    # uses its package dimensions for the skin, convex bands and fold joints.
    import fish_geometry
    import laminate_body
    from fish_display import shape

    width, height = print_scale
    ratio = height / np.ptp(laminate_body.EDGES)
    fish_geometry.SIZE[1:] = [width, height]
    laminate_body.EDGES *= ratio
    laminate_body.CENTRES *= ratio
    laminate_body.LENGTH = float(np.diff(laminate_body.EDGES)[0])
    shape.cache_clear()


def workcell(world, request, feed_offset_mm=0.):
    stage, scene = world.stage, request["scene"]
    UsdLux.DomeLight.Define(stage, "/World/RoomLight").CreateIntensityAttr(950.)
    key = UsdLux.DistantLight.Define(stage, "/World/WorkLight")
    key.CreateIntensityAttr(600.)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set((25., -28., -15.))
    def box(name, center, size, visible=False, orientation=None):
        return world.scene.add(FixedCuboid("/World/"+name, name=name, position=np.asarray(center),
                                           scale=np.asarray(size), size=1., visible=visible, orientation=orientation,
                                           color=np.array([.21, .20, .18])))
    (x0, y0), (x1, y1) = scene["visible_bounds_m"]
    board, deck = scene["board_x_m"], scene["deck_z_m"]
    store = Path("/x9").is_dir()
    if store:
        from sim3d.x9_store import install
        lane, surface = install(stage)
        scene["deck_z_m"] = surface
    else:
        survey_surface(stage, request["chest"], scene)
        # Extend the real support surfaces outside the chest scan for the wrist view.
        box("LabTable", [(x0+1.15)/2, 0., -.005], [1.15-x0, 1.4, .055], visible=True)
        box("CartonInterior", [board+.022, -.025, deck+.12], [.015, .63, .47], visible=True)
        box("ShelfDeck", [(x0+x1)/2, (y0+y1)/2, deck-.02], [x1-x0, y1-y0, .04])
        box("Backboard", [board+.01, (y0+y1)/2, deck+.13], [.02, y1-y0, .26])
        lo, hi = reference_bounds(scene)
        box("ShelfPouch", (lo+hi)/2, hi-lo)
    feed = json.loads(Path("/grasp/taught-route.json").read_text())["packets"][0]
    nominal = np.asarray(feed["feed_rotation"])
    pickup = np.asarray(feed["precision"]["pickup"])
    normal = pickup[:3, 1].copy()
    normal /= np.linalg.norm(normal)
    length = nominal[:, 2] - normal * (nominal[:, 2] @ normal)
    length /= np.linalg.norm(length)
    rot = np.column_stack((normal, np.cross(length, normal), length))
    point_on_film = nominal.T @ (pickup[:3, 3] - np.asarray(feed["feed_center_m"]))
    center = pickup[:3, 3] - rot @ point_on_film + length * feed_offset_mm / 1000.
    material(stage, "PrintedFilm", "/task/cod_snack_reference.jpg")
    material(stage, "ReverseFilm")
    set_film_dimensions(request["chest"]["print_scale_m"])
    if store:
        from sim3d.x9_store import stock
        stock(stage, lane, surface)
    staging = np.array([0., -12., 0.])
    pouch = Packet(stage, 0, 839110, center + staging, rot)
    carriage = []
    local = pouch.asset.local.copy()
    local[:, 2] += CENTRES[pouch.asset.band_ids]
    boundary = local @ rot.T + center
    bottom = boundary[:, 2].min()
    # Support the lower edge of the packet at the measured handoff pose.
    height = .040
    strip = boundary[boundary[:, 2] < bottom+height]
    along = np.array([-normal[1], normal[0], 0.])
    along /= np.linalg.norm(along)
    up = np.cross(normal, along)
    rail_q = Rotation.from_matrix(np.column_stack((normal, along, up))).as_quat()[[3, 0, 1, 2]]
    rail_center = strip.mean(axis=0)
    rail_center += up * (bottom + height/2 - rail_center[2]) / up[2]
    across = strip @ normal
    # A narrow channel supports the lower edge without filling the neutral jaw volume.
    horizontal = np.cross(along, [0., 0., 1.])
    axes = np.column_stack((horizontal, along, [0., 0., 1.]))
    footprint = strip @ axes
    lo, hi = footprint.min(axis=0), footprint.max(axis=0)
    middle = axes @ ((lo + hi) / 2)
    rest = np.array([*middle[:2], bottom-.005])
    carriage.append((box("FeedRest", rest + staging, [hi[0]-lo[0]+.012, hi[1]-lo[1]+.012, .010],
                         visible=True, orientation=Rotation.from_matrix(axes).as_quat()[[3, 0, 1, 2]]), rest))
    for side, position in [("Front", across.min()-.004), ("Rear", across.max()+.004)]:
        location = rail_center + normal*(position - rail_center @ normal)
        lip = box("FeedLip"+side, location+staging, [.007, hi[1]-lo[1]+.012, height], visible=True, orientation=rail_q)
        carriage.append((lip, location))
        contact = PhysxSchema.PhysxCollisionAPI.Apply(lip.prim)
        contact.CreateContactOffsetAttr(.0005)
        contact.CreateRestOffsetAttr(0.)
    return pouch, center, rot, carriage


def openarm(world):
    stage = world.stage
    add_reference_to_stage("/robot/openarm_v10_bimanual.usd", "/World/OpenArm")
    for prim in list(stage.Traverse()):
        if prim.IsInstance():
            prim.SetInstanceable(False)
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith("/World/OpenArm/"):
            continue
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        if prim.IsA(UsdPhysics.PrismaticJoint) and "finger_joint" in prim.GetName():
            if "finger_joint2" in prim.GetName():
                # One V10 motor moves both pads through the mechanical linkage.
                prim.GetAttribute("physxMimicJoint:rotY:naturalFrequency").Set(0.)  # rigid gearing
            else:
                drive = UsdPhysics.DriveAPI.Apply(prim, "linear")
                drive.CreateTypeAttr("force")
                drive.CreateMaxForceAttr(20.)
        if prim.IsA(UsdPhysics.RevoluteJoint):
            UsdPhysics.DriveAPI.Apply(prim, "angular").CreateTypeAttr("force")
    root = "/World/OpenArm/root_joint"
    IsaacSceneBuilder._apply_srdf_collision_filters(stage, root)
    grip = UsdShade.Material.Define(stage, "/World/Materials/Grip")
    # The pinned scene's jaw material and torsional contact patch, as in isaac_trial.
    rng = np.random.default_rng(83911)
    rng.uniform(size=(3, 3))
    rng.bit_generator.advance(1)
    friction = float(rng.uniform(.62, .85))
    api = UsdPhysics.MaterialAPI.Apply(grip.GetPrim())
    api.CreateStaticFrictionAttr(friction+.15)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0.)
    PhysxSchema.PhysxMaterialAPI.Apply(grip.GetPrim()).CreateFrictionCombineModeAttr("average")
    for side, sign in [("left", 1), ("right", -1)]:
        pad = UsdGeom.Cube.Define(stage, root+"/openarm_right_"+side+"_finger/PinchPad")
        pad.CreateSizeAttr(1.)
        pad.AddTranslateOp().Set((0., -sign*.0052, .058))
        pad.AddScaleOp().Set((.028, .009, .038))
        UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
        finger = pad.GetPrim().GetParent()
        for collider in Usd.PrimRange(finger):
            if collider.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(collider).Bind(grip, UsdShade.Tokens.strongerThanDescendants, "physics")
                contact = PhysxSchema.PhysxCollisionAPI.Apply(collider)
                contact.CreateContactOffsetAttr(.0007)
                contact.CreateRestOffsetAttr(0.)
                contact.CreateTorsionalPatchRadiusAttr(.009)
                contact.CreateMinTorsionalPatchRadiusAttr(.006)
    return world.scene.add(Robot(prim_path=root, name="openarm"))
