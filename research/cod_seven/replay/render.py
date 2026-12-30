"""Isaac Sim 4.5 RTX replay of a precomputed PhysX trajectory."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp

W, H = 1440, 810


def render(app, work):
    import carb
    import omni.replicator.core as rep
    import omni.usd
    from filmasset import new_skin
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    settings = carb.settings.get_settings()
    for k, v in [
        ("/rtx/post/aa/op", 3),
        ("/rtx/post/dlss/execMode", 2),
        ("/rtx/post/motionblur/enabled", False),
        ("/rtx/post/dof/enabled", False),
        ("/rtx/post/aa/quality", 4),
        ("/rtx/raytracing/ambientOcclusion/enabled", True),
        ("/rtx/raytracing/ambientOcclusion/radius", 0.16),
        ("/rtx/post/tonemap/op", 4),
        ("/rtx/post/tonemap/enabled", True),
        ("/rtx/post/tonemap/cameraShutter", 50.0),
        ("/rtx/post/tonemap/fNumber", 5.0),
        ("/rtx/post/tonemap/filmIso", 124.0),
        ("/rtx/post/tonemap/exposure", 0.0),
        ("/rtx/post/histogram/enabled", False),
    ]:
        settings.set(k, v)
    rep.orchestrator.set_capture_on_play(False)
    UsdGeom.Xform.Define(stage, "/World")
    plan = json.loads((work / "plan.json").read_text())
    poses = dict(np.load(work / "poses.npz"))
    desc = json.loads((work / "meshes.json").read_text())
    data = np.load(work / "meshes.npz")
    mats = {}

    def material(name, c, metal=0.0, rough=0.48):
        p = "/World/Looks/" + name
        a = UsdShade.Material.Define(stage, p)
        b = UsdShade.Shader.Define(stage, p + "/PBR")
        b.CreateIdAttr("UsdPreviewSurface")
        dc = b.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        dc.Set(Gf.Vec3f(*c))
        b.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        b.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        a.CreateSurfaceOutput().ConnectToSource(
            b.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        )
        mats[name] = a

    def bind(g, mat):
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(mats[mat])

    material("shell", (0.77, 0.8, 0.805), 0.20, 0.33)
    material("alu", (0.39, 0.43, 0.48), 0.68, 0.31)
    material("slate", (0.095, 0.12, 0.15), 0.31, 0.39)
    material("graphite", (0.029, 0.04, 0.056), 0.17, 0.43)
    material("rubber", (0.013, 0.016, 0.022), 0.02, 0.54)
    material("eye", (0.009, 0.016, 0.034), 0.57, 0.19)
    material("floor", (0.155, 0.19, 0.231), 0.02, 0.79)
    material("wall", (0.27, 0.33, 0.41), 0.07, 0.74)
    material("shelf", (0.62, 0.67, 0.72), 0.21, 0.46)
    material("panel", (0.297, 0.353, 0.421), 0.21, 0.44)
    material("tray", (0.28, 0.38, 0.455), 0.42, 0.41)
    material("trim", (0.022, 0.23, 0.265), 0.28, 0.30)
    material("amber", (0.93, 0.36, 0.048), 0.15, 0.40)

    def grp(path):
        return UsdGeom.Xform.Define(stage, path).AddTransformOp()

    def put(op, a):
        op.Set(Gf.Matrix4d(*[float(i) for i in a.T.reshape(-1)]))

    def box(name, pos, size, mat, root="/World", rot=0):
        c = UsdGeom.Cube.Define(stage, root + "/" + name)
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        if rot:
            c.AddRotateZOp().Set(rot)
        c.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
        bind(c, mat)
        return c

    def mesh(path, v, f, mat, n=None):
        m = UsdGeom.Mesh.Define(stage, path)
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, dtype="f")))
        m.CreateFaceVertexCountsAttr(
            Vt.IntArray.FromNumpy(np.full(len(f), f.shape[1], dtype="i"))
        )
        m.CreateFaceVertexIndicesAttr(
            Vt.IntArray.FromNumpy(np.ascontiguousarray(f.reshape(-1), dtype="i"))
        )
        m.CreateSubdivisionSchemeAttr().Set("none")
        m.CreateExtentAttr().Set(
            [Gf.Vec3f(*v.min(0).tolist()), Gf.Vec3f(*v.max(0).tolist())]
        )
        if n is not None:
            m.CreateNormalsAttr(
                Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n, dtype="f"))
            )
            m.SetNormalsInterpolation("vertex")
        bind(m, mat)
        return m

    links = {}
    for link, parts in desc.items():
        path = "/World/Robot/" + link
        op = grp(path)
        put(op, poses[link][0])
        if "right" in link:
            links[link] = op
        for key, shade in parts:
            mat = (
                "shell"
                if shade > 223
                else "alu"
                if shade >= 120
                else "slate"
                if shade >= 50
                else "graphite"
                if shade >= 20
                else "rubber"
            )
            mesh(
                path + "/" + key, data[key + "v"], data[key + "f"], mat, data[key + "n"]
            )
    data.close()
    # Fixed RGB-D housing proxies at the saved optical poses.
    cal = json.loads((work / "mount.json").read_text())
    for lab, mat in [
        ("Chest", np.array(cal["base_from_chest"])),
        ("Wrist", poses["openarm_left_hand"][0] @ np.array(cal["hand_from_wrist"])),
    ]:
        path = "/World/" + lab
        put(grp(path), mat)
        box("Housing", [0, 0, -0.014], [0.095, 0.026, 0.024], "alu", path)
        box("Face", [0, 0, -0.0016], [0.093, 0.024, 0.003], "graphite", path)
        for k, d in enumerate([-0.037, -0.014, 0.002, 0.037]):
            lens = UsdGeom.Cylinder.Define(stage, path + "/Lens" + str(k))
            lens.CreateRadiusAttr(0.006 if k != 1 else 0.004)
            lens.CreateHeightAttr(0.003)
            lens.AddTranslateOp().Set(Gf.Vec3d(d, 0, 0.0001))
            bind(lens, "eye")
    box("Floor", [0.0, 0.0, -0.054], [6.0, 6.0, 0.1], "floor")
    box("Backdrop", [0.0, 1.5, 0.85], [6.0, 0.02, 3.0], "wall")
    box("Endwall", [1.75, 0.0, 0.85], [0.02, 6.0, 3.0], "wall")
    for ob in plan["obstacles"]:
        name = ob["name"]
        mat = (
            "shelf"
            if name in ["shelf", "upper"]
            else "panel"
            if name == "back"
            else "tray"
            if name == "feed"
            else "trim"
            if name.startswith("feed_")
            else "amber"
        )
        box(name, ob["center"], ob["size"], mat)
    for label, height in [("lo", 0.3265), ("hi", 0.6625)]:
        box("Edge" + label, [0.4268, -0.015, height], [0.001, 0.67, 0.012], "trim")
        box("Skirt" + label, [0.57, -0.3501, height], [0.28, 0.001, 0.012], "trim")
    for n, y in enumerate([-0.337, 0.308]):
        box("Leg" + str(n), [0.722, y, 0.335], [0.026, 0.026, 0.68], "slate")
        box("Base" + str(n), [0.582, y, 0.012], [0.312, 0.026, 0.031], "slate")
    packet = new_skin(stage)
    for i in range(2):
        k = "pad" + str(i)
        pa = "/World/Pad" + str(i)
        links[k] = grp(pa)
        box("Pad", [0, 0, 0], [0.028, 0.009, 0.038], "rubber", pa)
    dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
    dome.CreateIntensityAttr(360.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Key")
    sun.CreateIntensityAttr(1750.0)
    sun.CreateAngleAttr(12.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(22, -33, -10))
    sun.CreateColorAttr(Gf.Vec3f(1, 0.96, 0.9))
    fill = UsdLux.DistantLight.Define(stage, "/World/Fill")
    fill.CreateIntensityAttr(780.0)
    fill.CreateAngleAttr(18.0)
    fill.AddRotateXYZOp().Set(Gf.Vec3f(53, 17, -10))
    fill.CreateColorAttr(Gf.Vec3f(0.79, 0.89, 1.0))
    cam = UsdGeom.Camera.Define(stage, "/World/Review")
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.006, 20))
    cop = cam.AddTransformOp()

    def look(eye, aim, lens):
        cop.Set(
            Gf.Matrix4d()
            .SetLookAt(
                Gf.Vec3d(*map(float, eye)),
                Gf.Vec3d(*map(float, aim)),
                Gf.Vec3d(0, 0, 1),
            )
            .GetInverse()
        )
        cam.GetFocalLengthAttr().Set(lens)

    def bracket(name, a, b, width):
        a = np.array(a)
        b = np.array(b)
        z = (b - a) / np.linalg.norm(a - b)
        x = np.cross([0, 1, 0], z)
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.eye(4)
        m[:3, :3] = np.stack([x, y, z], axis=1)
        m[:3, 3] = (a + b) / 2
        path = "/World/" + name
        put(grp(path), m)
        box(
            "Support",
            [0, 0, 0],
            [width, width, np.linalg.norm(a - b)],
            "graphite",
            path,
        )

    def pt(T, v):
        return (T @ np.r_[v, 1.0])[:3]

    hl = poses["openarm_left_hand"][0]
    wl = hl @ np.array(cal["hand_from_wrist"])
    ch = np.array(cal["base_from_chest"])
    bracket(
        "WristMount", pt(hl, [0.014, -0.014, 0.0]), pt(wl, [0.005, 0, -0.019]), 0.018
    )
    bracket("ChestMount", [0.029, 0.034, 0.656], pt(ch, [0.0, 0.0, -0.017]), 0.025)
    wide3 = ([-0.66, -1.77, 1.05], [0.214, -0.02, 0.333], 38.5)
    pickup = ([-0.271, -0.386, 0.509], [0.291, -0.072, 0.356], 46.0)
    travel = ([-0.249, -0.644, 0.608], [0.35, 0.013, 0.427], 36.5)
    placement = ([-0.123, -0.296, 0.56], [0.424, 0.105, 0.431], 41.0)
    profile = ([0.237, -0.629, 0.554], [0.429, 0.101, 0.425], 48.0)
    ending = ([0.015, -0.044, 0.485], [0.43, 0.114, 0.4], 37.5)
    angles = [wide3, pickup, travel, placement, profile, placement, wide3, ending]
    cuts = [0.0, 5.86, 11.15, 17.32, 19.88, 21.55, 23.6, 31.8]
    pktOp = grp("/World/Pouch1")

    def show(frame, shot):
        for key, op in links.items():
            put(op, poses[key][frame])
        centre = poses["ps"][frame, 3]
        base = poses["Rs"][frame, 3]
        transform = np.eye(4)
        transform[:3, :3] = base
        transform[:3, 3] = centre
        put(pktOp, transform)
        packet.update_visual(
            (poses["ps"][frame] - centre) @ base, base.T @ poses["Rs"][frame]
        )
        look(*shot)

    show(0, wide3)
    rp = rep.create.render_product(cam.GetPath().pathString, (W, H))
    annot = rep.AnnotatorRegistry.get_annotator("rgb")
    annot.attach([rp])

    def take(num):
        rep.orchestrator.step(rt_subframes=num, delta_time=0.0, pause_timeline=True)
        a = np.asarray(annot.get_data())
        if a.ndim != 3:
            print("Extra capture", a.shape, flush=True)
            for _ in range(6):
                rep.orchestrator.step(rt_subframes=3)
                a = np.asarray(annot.get_data())
                if a.ndim == 3:
                    break
        return a.reshape(H, W, -1)[:, :, :3].copy()

    print("READY", flush=True)
    for n in range(48):
        app.update()
    print("WARMED", flush=True)
    t0 = time.time()
    with open(work / "frames.rgb", "wb") as raw:
        previous = None
        for j, stamp in enumerate(poses["t"]):
            angle = int(np.searchsorted(cuts, stamp, side="right") - 1)
            show(j, angles[angle])
            pix = take(10 if angle != previous else 2)
            if not 10 < pix.mean() < 237:
                raise ValueError("Bad frame " + str(j))
            raw.write(pix.tobytes())
            if j % 60 == 0 or previous != angle:
                print(
                    "FRAME",
                    j,
                    round(stamp, 3),
                    angle,
                    round(pix.mean(), 2),
                    round(time.time() - t0, 2),
                    flush=True,
                )
            previous = angle
    print("FINISH", j + 1, round(time.time() - t0, 2), flush=True)
    annot.detach([rp])


if __name__ == "__main__":
    workdir = Path(sys.argv[1]).resolve()
    app = SimulationApp(
        {
            "headless": True,
            "width": W,
            "height": H,
            "renderer": "RayTracedLighting",
            "anti_aliasing": 3,
            "multi_gpu": False,
            "sync_loads": True,
            "disable_viewport_updates": True,
            "extra_args": [
                "--/app/asyncRendering=false",
                "--/renderer/multiGpu/enabled=false",
                "--/app/renderer/skipWhileMinimized=false",
                "--/app/runLoops/main/rateLimitEnabled=false",
                "--/app/fastShutdown=true",
                "--/renderer/activeGpu=0",
                "--/app/extensions/registryEnabled=false",
            ],
        }
    )
    try:
        render(app, workdir)
    finally:
        app.close()
