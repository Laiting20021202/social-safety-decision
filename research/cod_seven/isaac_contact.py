"""Isaac Sim 4.5 offline contact test with the lab's free 7-band cod packet."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

DEFAULT_SOURCE = Path(__file__).resolve().parents[1] / "three_bag_imitation"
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


def simulate(args, data, app):
    import numpy as np
    import omni.physx
    from isaacsim.core.api import World
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
    from isaacsim.core.prims import RigidPrim
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdPhysics, UsdShade
    from scipy.spatial.transform import Rotation as R
    from scipy.spatial.transform import Slerp

    source = args.source.resolve()
    sys.path.insert(0, str(source))
    from soft_packet import Packet, connect

    spec = json.loads(data)
    dt = 1 / args.hz
    world = World(
        stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=1 / 60, backend="numpy"
    )
    stage = app.context.get_stage()
    for name in ["PrintedFilm", "ReverseFilm"]:
        UsdShade.Material.Define(stage, "/World/Materials/" + name)
    tcp = spec["tcp"]
    tcp = np.asarray(tcp, float)
    e = spec["events"]
    ticks = np.arange(round(e["end"] / dt) + 1) * dt
    centers = np.stack(
        [np.interp(ticks, tcp[:, 0], axis) for axis in tcp[:, 1:4].T], axis=1
    )
    rot = Slerp(tcp[:, 0], R.from_quat(tcp[:, 4:]))(ticks.clip(tcp[0, 0], tcp[-1, 0]))
    orient = rot.as_quat()
    dims = np.array([0.028, 0.009, 0.038])
    mass = 0.070
    mu = 0.7155010440473636

    def box(name, p, size, mu_s, mu_d, **kw):
        mat = PhysicsMaterial(
            prim_path="/World/Mat" + name,
            static_friction=mu_s,
            dynamic_friction=mu_d,
            restitution=0.0,
        )
        cls = DynamicCuboid if "mass" in kw else FixedCuboid
        b = cls(
            prim_path="/World/" + name,
            name=name,
            position=np.asarray(p, float),
            size=1.0,
            scale=np.asarray(size, float),
            physics_material=mat,
            **kw,
        )
        b.set_rest_offset(0.0)
        b.set_contact_offset(0.0007 if cls is DynamicCuboid else 0.00035)
        if cls is DynamicCuboid:
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(b.prim)
            body.CreateSolverPositionIterationCountAttr(32)
            body.CreateSolverVelocityIterationCountAttr(8)
            body.CreateSleepThresholdAttr(0.0)
            PhysxSchema.PhysxContactReportAPI.Apply(b.prim).CreateThresholdAttr(0.0)
            UsdPhysics.MassAPI.Apply(b.prim).CreateDiagonalInertiaAttr(Gf.Vec3f(0.0001))
        return b

    names = []
    for j, o in enumerate(spec["obstacles"]):
        names.append(o["name"])
        frame = np.asarray(o.get("rot", np.eye(3)), float)
        if (
            frame.shape != (3, 3)
            or not np.allclose(frame.T @ frame, np.eye(3), atol=1e-5)
            or np.linalg.det(frame) < 0.0
        ):
            raise ValueError(f"Invalid fixture rotation {o['name']}")
        box(
            "Fixture" + str(j),
            o["center"],
            o["size"],
            0.45,
            0.3825,
            orientation=np.roll(R.from_matrix(frame).as_quat(), 1),
        )
    # Each band has its own free pose and contacts. No coupling to TCP.
    center = np.asarray(spec["pouch_center"], float)
    upright = np.asarray(spec["pouch_rot"], float)
    packet = Packet(stage, 0, args.seed, center, upright)
    # Native V10 hand. TCP is at z=80 mm, pad centre at 15+58=73 mm.
    # The closed pad y-offset is 6-5.2=0.8 mm and half-width 4.5 mm.
    gap = (args.gap_mm / 1000.0) * (
        1.0
        - np.clip((ticks - e["close"]) / 0.65, 0, 1)
        + np.clip((ticks - e["release"]) / 0.65, 0, 1)
    )
    targets = []
    for i, sign in enumerate([-1.0, 1.0]):
        local = np.column_stack(
            (np.zeros_like(gap), sign * (gap + 0.0045), np.full_like(gap, -0.007))
        )
        targets.append(centers + rot.apply(local))
        box(
            "Pad" + str(i),
            targets[-1][0],
            dims,
            mu + 0.15,
            mu,
            mass=mass,
            orientation=np.roll(orient[0], 1),
        )
    pads = world.scene.add(RigidPrim("/World/Pad.*", name="pads"))
    world.reset()
    _physics = connect([packet])  # Keep tensor views alive until the last state sample.
    packet.supply(
        center, upright
    )  # Only initial placement. No subsequent pouch drives.
    print("MODEL", json.dumps(packet.spec), flush=True)
    targets = np.stack(targets, axis=1)
    velocities = np.gradient(targets, dt, axis=0)
    n = len(ticks)
    ps = np.empty((n, 7, 3))
    Rs = np.empty((n, 7, 3, 3))
    qq = np.empty((n, 2, 7))
    band_force = np.zeros((n, 2, 7))
    fixture_force = np.zeros((n, len(names)))
    pad_fixture = np.zeros((n, 2, len(names)))
    bottom = np.empty(n)
    servo = np.empty((n, 2, 3))

    # Per-step normal impulse divided by dt is a contact indicator, not a calibrated load.
    def contact(headers, points):
        for h in headers:
            if h.num_contact_data == 0:
                continue
            a, b = sorted(
                str(PhysicsSchemaTools.intToSdfPath(x)) for x in (h.actor0, h.actor1)
            )
            if not ("/Pouch1/" in b or "/Fixture" in a):
                continue
            normal = (
                sum(
                    abs(np.dot(list(point.impulse), list(point.normal)))
                    for point in points[
                        h.contact_data_offset : h.contact_data_offset
                        + h.num_contact_data
                    ]
                )
                / dt
            )
            if "/Pad" in a and "/Pouch1/" in b:
                band_force[i, int(a[-1]), int(b[-1])] += normal
            if "/Fixture" in a:
                k = int(a.split("Fixture")[-1])
                if "/Pouch1/" in b:
                    fixture_force[i, k] += normal
                elif "/Pad" in b:
                    pad_fixture[i, int(b[-1]), k] += normal

    _subscription = (
        omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
            contact
        )
    )
    for i, t in enumerate(ticks):
        pos, q = pads.get_world_poses()
        vel = pads.get_velocities()
        delta = (rot[i] * R.from_quat(np.roll(q, -1, axis=1)).inv()).as_rotvec()
        f = 2300.0 * (targets[i] - pos) + 22.0 * (velocities[i] - vel[:, :3])
        # Euclidean saturation is invariant under tool rotation. Add gravity compensation separately.
        f *= np.minimum(
            1.0,
            args.force / np.maximum(1e-12, np.linalg.norm(f, axis=1, keepdims=True)),
        )
        servo[i] = f
        torque = 4.0 * delta - 0.035 * vel[:, 3:]
        pads.apply_forces_and_torques_at_pos(
            (f + [0.0, 0.0, 9.81 * mass]).astype(np.float32), torque.astype(np.float32)
        )
        world.step(render=False)
        pos, q = pads.get_world_poses()
        qq[i, :, :3] = pos
        qq[i, :, 3:] = np.roll(q, -1, axis=1)
        ps[i], Rs[i] = packet.state()
        bottom[i] = packet.asset.boundary(ps[i], Rs[i])[:, 2].min()
        if i % args.hz == 0:
            print(
                "STEP",
                round(t, 3),
                np.round(ps[i].mean(0), 4),
                "bottom",
                round(bottom[i], 4),
                "force",
                band_force[i].sum(1).round(3),
                flush=True,
            )
    bend = Rs[:, :-1].transpose(0, 1, 3, 2) @ Rs[:, 1:]
    fold = np.degrees(R.from_matrix(bend.reshape(-1, 3, 3)).magnitude()).reshape(n, 6)
    tilt = np.degrees(np.arccos(Rs[:, 3, 2, 2].clip(-1.0, 1.0)))
    yaw = np.degrees(np.arctan2(Rs[:, 3, 1, 0], Rs[:, 3, 0, 0]))
    force = band_force.sum(2)
    held = (ticks >= e["lift"]) & (ticks < e["release"])
    params = {
        "seed": args.seed,
        "hz": args.hz,
        "max_force_N": args.force,
        "gap_mm": args.gap_mm,
        "material": packet.spec,
        "pad_static_friction": mu + 0.15,
        "pad_dynamic_friction": mu,
        "input_sha256": hashlib.sha256(data).hexdigest(),
        "simulation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sources": {
            str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                source / "soft_packet.py",
                *sorted((source / "thin_pouch").glob("*.py")),
            ]
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        t=ticks,
        tcp=np.c_[centers, orient],
        pad0=qq[:, 0],
        pad1=qq[:, 1],
        ps=ps,
        Rs=Rs,
        force=force,
        band_force=band_force,
        fixture_force=fixture_force,
        pad_fixture=pad_fixture,
        fixtures=np.asarray(names),
        bottom=bottom,
        fold=fold,
        tilt=tilt,
        yaw=yaw,
        servo=servo,
        pad_size=dims,
        metadata=json.dumps(params),
        seed=args.seed,
    )
    print(
        "TRACE",
        args.output,
        "bilateral",
        np.mean(force[held].min(1) > 0.05),
        "peak_fold",
        fold.max(),
        "tilt_end",
        tilt[-1],
        "yaw_end",
        yaw[-1],
        "bottom_end",
        bottom[-1],
        "fixture_hits",
        pad_fixture.max(initial=0),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Path to three_bag_imitation containing soft_packet.py and thin_pouch/",
    )
    parser.add_argument("seed", type=int, nargs="?", default=230)
    parser.add_argument("--hz", type=int, choices=(240, 480), default=480)
    parser.add_argument("--force", type=float, default=7.0)
    parser.add_argument(
        "--gap-mm",
        type=float,
        default=30.0,
        help="Single-side open gap measured from the TCP centre plane to the pad face",
    )
    args = parser.parse_args()
    if not 0.0 < args.gap_mm <= 40.3 or not 0.0 < args.force < float("inf"):
        parser.error("Use 0 < gap-mm <= 40.3 and a positive finite force")
    if (
        not (args.source / "soft_packet.py").is_file()
        or not (args.source / "thin_pouch/laminate_body.py").is_file()
    ):
        parser.error(
            f"Missing packet model at {args.source}. Set --source to the three_bag_imitation directory."
        )
    data = args.input.read_bytes()
    from isaacsim import SimulationApp

    with TemporaryDirectory(prefix="cod-soft-") as folder:
        kit = Path(folder) / "physics.kit"
        kit.write_text(PHYSICS_KIT)
        app = SimulationApp(
            {"headless": True, "create_new_stage": True, "fast_shutdown": False},
            experience=str(kit),
        )
        try:
            simulate(args, data, app)
        finally:
            app.close()


if __name__ == "__main__":
    main()
