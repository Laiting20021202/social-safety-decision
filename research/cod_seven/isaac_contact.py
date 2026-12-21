"""Isaac Sim 4.5 contact-only fixture test. No ROS, arm driver or camera input.

Replay the plan at the two finite finger pads. Servo forces and torques act only
on those dynamic bodies. The side-seam pouch is a single free rigid body. No deformation is modeled.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

# The 4.5 base Python app initializes RTX even without a viewport. Use only
# the installed core/loop extensions when physics is the only output.
PHYSICS_KIT = """[package]
title = "Isaac Pouch Contact"
version = "4.5.0"
[dependencies]
"omni.kit.loop-isaac" = {}
"isaacsim.core.api" = {}
"isaacsim.simulation_app" = {}
[settings]
app.fastShutdown = false
app.settings.persistent = false
app.renderer.enabled = false
app.viewport.createDefaultViewport = false
persistent.app.stage.upAxis = "Z"
[settings.app.exts.folders]
'++' = [ "${kit}/../exts", "${kit}/../extscache", "${kit}/../extsPhysics", "${kit}/../extsDeprecated" ]
"""


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--headless", action="store_true")
    cli.add_argument("--mass", type=float, default=0.035)
    cli.add_argument("--friction", type=float, default=0.8)
    cli.add_argument("--force", type=float, default=7.0)
    cli.add_argument("--deck", default="shelf")
    cli.add_argument(
        "--seam-mm",
        type=float,
        help="Vary only the effective thickness of the side seam",
    )

    cli.add_argument(
        "--wait-s", type=float, default=0.0, help="Extra hold after the 20 mm test lift"
    )
    args = cli.parse_args()
    if not 0 <= args.wait_s <= 45:
        cli.error("Use an extra wait between 0 and 45 seconds")
    if args.mass <= 0 or args.friction < 0 or args.force <= 0:
        cli.error("Mass and force must be positive and friction nonnegative.")
    data = args.input.read_bytes()
    from isaacsim import SimulationApp

    with TemporaryDirectory(prefix="cod-contact-") as folder:
        kit = Path(folder) / "physics.kit"
        if args.headless:
            kit.write_text(PHYSICS_KIT)
        simulation_app = SimulationApp(
            {
                "headless": args.headless,
                "create_new_stage": True,
                "width": 1280,
                "height": 720,
                "renderer": "RayTracedLighting",
                "fast_shutdown": False,
            },
            experience=str(kit) if args.headless else "",
        )
        try:
            spec = json.loads(data)
            if args.seam_mm is not None:
                if not 0.1 <= args.seam_mm <= 4.0:
                    cli.error("Effective thickness must lie between 0.1 and 4 mm")
                spec["seam"]["size"][1] = args.seam_mm / 1000
            if args.wait_s:
                stop = (spec["events"]["rise"] + spec["events"]["hold"]) / 2
                for row in spec["tcp"]:
                    if row[0] >= stop:
                        row[0] += args.wait_s
                for phase, time in spec["events"].items():
                    if time >= stop:
                        spec["events"][phase] += args.wait_s
            result = simulate(spec, simulation_app, args)
            result["extra_hold_s"] = args.wait_s
            result["input_sha256"] = hashlib.sha256(data).hexdigest()
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print("CONTACT_TEST", result["checks"], flush=True)
        finally:
            simulation_app.close()
    if not result["passed"]:
        raise SystemExit(1)


def pouch_shapes(spec):
    """Two boxes in pouch coordinates. The side seal joins the front right edge."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    size = np.asarray(spec["pouch_size"], float)
    seam = spec["seam"]
    ext = np.asarray(seam["size"], float)
    offset = np.asarray(seam["center"], float)
    yaw = Rotation.from_euler("z", seam["yaw_deg"], degrees=True)
    joint = offset + yaw.apply([ext[0] / 2, 0, 0])
    if not (
        np.isfinite([size, ext, offset]).all()
        and min(*size, *ext) > 0
        and np.allclose(joint, [-size[0] / 2, -size[1] / 2, 0])
        and np.isclose(size[2], ext[2])
    ):
        raise ValueError(
            "The side seal must meet the right front edge along the full pouch height"
        )
    return [
        ("Body", np.zeros(3), size, Rotation.identity()),
        ("Seam", offset, ext, yaw),
    ]


def pouch_corners(spec):
    """Both sets of vertices matter when the free pouch pitches or rolls."""
    from itertools import product

    import numpy as np

    signs = np.array(list(product([-0.5, 0.5], repeat=3)))
    return np.vstack(
        [pos + rot.apply(signs * dims) for _, pos, dims, rot in pouch_shapes(spec)]
    )


def side_seam_body(stage, path, spec, center, mass, attitude=None):
    """Place both collision shapes on a single free rigid body."""
    import numpy as np
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.api.objects import FixedCuboid
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    pouch = UsdGeom.Xform.Define(stage, path)
    pouch.AddTranslateOp().Set(Gf.Vec3d(*center))
    UsdPhysics.RigidBodyAPI.Apply(pouch.GetPrim())
    phys = PhysxSchema.PhysxRigidBodyAPI.Apply(pouch.GetPrim())
    phys.CreateSolverPositionIterationCountAttr(32)
    phys.CreateSolverVelocityIterationCountAttr(4)
    phys.CreateSleepThresholdAttr(0.0)
    UsdPhysics.MassAPI.Apply(pouch.GetPrim()).CreateMassAttr(mass)
    material = PhysicsMaterial(
        path + "Material",
        static_friction=0.45,
        dynamic_friction=0.3825,
        restitution=0.0,
    )
    # FixedCuboid only adds collision shapes. The parent owns both shapes
    # and PhysX computes the combined inertia for uniform density.
    for label, translation, dims, rot in pouch_shapes(spec):
        shape = FixedCuboid(
            path + "/" + label,
            translation=translation,
            orientation=np.roll(rot.as_quat(), 1),
            scale=dims,
            size=1.0,
            physics_material=material,
        )
        shape.set_rest_offset(0.0)
        shape.set_contact_offset(0.00035)
    if attitude is not None:
        x, y, z, w = attitude.as_quat()
        pouch.AddOrientOp().Set(Gf.Quatf(float(w), float(x), float(y), float(z)))


def simulate(spec, app, args):
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
    from isaacsim.core.prims import RigidPrim
    from pxr import Gf, PhysxSchema, UsdLux, UsdPhysics
    from scipy.spatial.transform import Rotation, Slerp

    dt = 1 / 480
    world = World(
        stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=1 / 60, backend="numpy"
    )
    stage = app.context.get_stage()
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(250.0)
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(700.0)
    tcp = np.asarray(spec["tcp"], float)
    e = spec["events"]
    ticks = np.arange(round(e["end"] / dt) + 1) * dt
    centers = np.stack(
        [np.interp(ticks, tcp[:, 0], axis) for axis in tcp[:, 1:4].T], axis=1
    )
    rotations = Slerp(tcp[:, 0], Rotation.from_quat(tcp[:, 4:]))(
        ticks.clip(tcp[0, 0], tcp[-1, 0])
    )
    pouch_center = np.array(spec["pouch_center"], float)
    size = np.array(spec["pouch_size"], float)
    corners = pouch_corners(spec)
    pad_size = [0.022, 0.010, 0.015]
    pad_mass = 0.070

    # The pad drive is compliant. Its inertia includes the reflected finger carriage.
    def box(path, pos, dims, mu, **kwargs):
        mat = PhysicsMaterial(
            prim_path="/World/Mat" + path,
            static_friction=mu,
            dynamic_friction=0.85 * mu,
            restitution=0.0,
        )
        cls = DynamicCuboid if "mass" in kwargs else FixedCuboid
        body = cls(
            prim_path="/World/" + path,
            name=path,
            position=np.array(pos),
            size=1.0,
            scale=np.array(dims),
            physics_material=mat,
            **kwargs,
        )
        body.set_rest_offset(0.0)
        body.set_contact_offset(0.00035)
        if cls is DynamicCuboid:
            phys = PhysxSchema.PhysxRigidBodyAPI.Apply(body.prim)
            phys.CreateSolverPositionIterationCountAttr(32)
            phys.CreateSolverVelocityIterationCountAttr(4)
            phys.CreateSleepThresholdAttr(0.0)
        return body

    filters = []
    for i, obs in enumerate(spec["obstacles"]):
        fixture = box("Fixture" + str(i), obs["center"], obs["size"], 0.45)
        filters.append(fixture.prim_path)
    side_seam_body(stage, "/World/Pouch", spec, pouch_center, args.mass)
    gap = (
        0.040
        - 0.040 * np.clip((ticks - e["close"]) / 0.65, 0, 1)
        + 0.040 * np.clip((ticks - e["release"]) / 0.65, 0, 1)
    )
    targets = []
    for index, sign in enumerate([-1.0, 1.0]):
        local = np.column_stack(
            [
                np.zeros_like(gap),
                sign * (gap + pad_size[1] / 2),
                np.full_like(gap, 0.007),
            ]
        )
        path = centers + rotations.apply(local)
        targets.append(path)
        b = box(
            "Pad" + str(index),
            path[0],
            pad_size,
            args.friction,
            mass=pad_mass,
            orientation=np.roll(rotations[0].as_quat(), 1),
        )
        UsdPhysics.MassAPI.Apply(b.prim).CreateDiagonalInertiaAttr(Gf.Vec3f(0.0001))
    pad = world.scene.add(RigidPrim("/World/Pad.*", name="pads"))
    bag = world.scene.add(
        RigidPrim(
            "/World/Pouch",
            name="item",
            max_contact_count=64,
            contact_filter_prim_paths_expr=["/World/Pad0", "/World/Pad1", *filters],
        )
    )
    world.reset()
    targets = np.stack(targets, axis=1)
    velocities = np.gradient(targets, dt, axis=0)
    samples = []
    face_errors = []
    body_gaps = []
    pad_torques = []
    for i, t in enumerate(ticks):
        pos, quat = pad.get_world_poses()
        vel = pad.get_velocities()
        err = (
            rotations[i] * Rotation.from_quat(np.roll(quat, -1, axis=1)).inv()
        ).as_rotvec()
        force = (targets[i] - pos) * 2300 + (velocities[i] - vel[:, :3]) * 22
        force = np.clip(force, -args.force, args.force) + [0.0, 0.0, 9.81 * pad_mass]
        torque = 4.0 * err - 0.035 * vel[:, 3:]
        pad.apply_forces_and_torques_at_pos(
            force.astype(np.float32), torque.astype(np.float32)
        )
        world.step(render=False)
        if not args.headless and i % 8 == 0:
            world.render()
        p, q = bag.get_world_poses()
        rot = Rotation.from_quat(np.roll(q[0], -1)).as_matrix()
        bottom = float(p[0, 2] + (corners @ rot[2]).min())
        # A positive gap on any body axis rules out a pad touching the main
        # pouch. Thus simultaneous measured contacts must be on the side seam.
        pad_pos, pad_q = pad.get_world_poses()
        pad_rot = Rotation.from_quat(np.roll(pad_q, -1, axis=1)).as_matrix()
        extents = abs(rot.T @ pad_rot) @ (np.array(pad_size) / 2)
        gaps = abs((pad_pos - p[0]) @ rot) - extents - size / 2
        body_gaps.append(gaps.max(axis=1))
        pad_torques.append(np.linalg.norm(torque, axis=1))
        speed = bag.get_velocities()[0]
        forces = bag.get_contact_force_matrix(dt=dt)
        contacts = np.linalg.norm(forces.sum(axis=0), axis=1)
        face_errors.append(np.rad2deg(np.arccos(np.clip(rot[0, 0], -1, 1))))
        tilt = np.rad2deg(np.arccos(np.clip(rot[2, 2], -1, 1)))
        samples.append(
            [
                t,
                *p[0],
                bottom,
                tilt,
                np.linalg.norm(speed[:3]),
                np.linalg.norm(speed[3:]),
                *contacts,
            ]
        )
        if i % 480 == 0:
            print("PHYSX", np.round(samples[-1], 4), flush=True)
    result = evaluate(np.asarray(samples), e, spec, centers, np, args, pad_size, dt)
    result["model"] = (
        "Isaac Sim 4.5, free rigid pouch with side seam and two force-driven pads"
    )
    result["seam"] = spec["seam"]
    grasped = (ticks >= e["lift"] - 0.2) & (ticks < e["release"])
    gap_min = np.array(body_gaps)[grasped].min(axis=0)
    result["min_pad_to_main_body_separation_m"] = gap_min.tolist()
    result["max_pad_servo_torque_Nm"] = (
        np.array(pad_torques)[grasped].max(axis=0).tolist()
    )
    result["checks"]["pads_clear_of_main_body"] = bool(gap_min.min() > 0.00070)
    result["below_combined_contact_offset"] = spec["seam"]["size"][1] < 0.00070
    result["deformation_verified"] = False
    result["max_face_deviation_during_hold_deg"] = float(
        max(np.array(face_errors)[(ticks >= e["lift"]) & (ticks < e["release"])])
    )
    result["final_face_deviation_deg"] = float(face_errors[-1])
    result["checks"]["front_facing"] = bool(max(face_errors[-480:]) < 10.0)
    result["passed"] = all(result["checks"].values())
    result["first_failure"] = next(
        (name for name, ok in result["checks"].items() if not ok), None
    )
    return result


def evaluate(a, e, spec, centers, np, args, pad_size, dt):
    t = a[:, 0]
    names = [b["name"] for b in spec["obstacles"]]
    deck = names.index(args.deck)
    z = spec["obstacles"][deck]["center"][2] + spec["obstacles"][deck]["size"][2] / 2
    grip = (t >= e["lift"] - 0.2) & (t < e["lift"])
    carry = (t >= e["carry"]) & (t < e["lower"])
    hold = (t >= e["lift"]) & (t < e["release"])
    withdrawn = t >= e["retreat"]
    hold_test = (t >= e.get("hold", e["carry"] - 0.2)) & (t < e.get("rise", e["carry"]))
    end = t >= max(e["retreat"], e["end"] - 1.0)
    contact = np.min(a[:, 8:10], axis=1) > 0.05
    drift = np.linalg.norm(
        (a[:, 1:4] - centers) - (a[grip, 1:4] - centers[grip]).mean(axis=0), axis=1
    )
    target = centers[np.argmin(abs(t - e["release"]))] + (
        a[grip, 1:4] - centers[grip]
    ).mean(axis=0)
    final_error = np.linalg.norm(a[end, 1:3] - target[:2], axis=1).max()
    checks = {
        "finite": bool(np.isfinite(a).all()),
        "pinch": bool(contact[grip].mean() > 0.95),
        "lift": bool(a[hold_test, 4].min() > a[grip, 4].mean() + 0.010),
        "clearance": bool(a[carry, 4].min() > z + 0.005),
        "carry": bool(contact[hold].mean() > 0.95 and drift[hold].max() < 0.015),
        "release": bool(a[withdrawn, 8:10].max() < 0.05),
        "shelf": bool(
            (a[withdrawn, 10 + deck] > 0.05).mean() > 0.95
            and abs(a[withdrawn, 4] - z).max() < 0.004
        ),
        "placed": bool(final_error < 0.025),
        "upright": bool(
            a[end, 5].max() < 10.0 and a[end, 6].max() < 0.01 and a[end, 7].max() < 0.1
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "motion_authorized": False,
        "first_failure": next((name for name, ok in checks.items() if not ok), None),
        "max_final_xy_error_m": final_error,
        "min_test_lift_m": a[hold_test, 4].min() - a[grip, 4].mean(),
        "min_shelf_clearance_during_carry_m": a[carry, 4].min() - z,
        "withdrawn_duration_s": t[-1] - e["retreat"],
        "withdrawn_shelf_contact_fraction": (a[withdrawn, 10 + deck] > 0.05).mean(),
        "median_pad_force_N": np.median(a[hold, 8:10], axis=0).tolist(),
        "max_fixture_force_N": dict(zip(names, np.max(a[:, 10:], axis=0))),
        "mass_kg": args.mass,
        "friction_pad": args.friction,
        "force_limit_per_axis_N": args.force,
        "pad_size_m": pad_size,
        "dt_s": dt,
        "samples": len(t),
        "grip_contact_fraction": contact[grip].mean(),
        "hold_contact_fraction": contact[hold].mean(),
        "min_bottom_carry_m": a[carry, 4].min(),
        "max_hold_drift_m": drift[hold].max(),
        "final_shelf_contact_fraction": (a[end, 10 + deck] > 0.05).mean(),
        "max_final_tilt_deg": a[end, 5].max(),
        "max_final_speed_m_s": a[end, 6].max(),
        "trace_columns": [
            "t",
            "x",
            "y",
            "z",
            "bottom_z",
            "tilt_deg",
            "speed",
            "angular_speed",
            "pad0_N",
            "pad1_N",
            *names,
        ],
        "events": {
            key: a[np.argmin(abs(t - time))].round(6).tolist()
            for key, time in e.items()
        },
    }


if __name__ == "__main__":
    main()
