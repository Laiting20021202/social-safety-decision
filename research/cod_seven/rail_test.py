"""Independent gravity release stress test for the front lip and rear stop (Isaac Sim 4.5)."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from isaac_contact import PHYSICS_KIT, pouch_corners, side_seam_body


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("plan", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--headless", action="store_true")
    cli.add_argument(
        "--angular-speed",
        type=float,
        default=1.0,
        help="Initial pitch rate magnitude in rad/s",
    )
    args = cli.parse_args()
    if not 0 <= args.angular_speed <= 5:
        cli.error("Use a release pitch speed between 0 and 5 rad/s")
    data = args.plan.read_bytes()
    from isaacsim import SimulationApp

    with TemporaryDirectory(prefix="cod-rails-") as folder:
        kit = Path(folder) / "physics.kit"
        if args.headless:
            kit.write_text(PHYSICS_KIT)
        simulation_app = SimulationApp(
            {
                "headless": args.headless,
                "width": 1280,
                "height": 720,
                "renderer": "RayTracedLighting",
                "fast_shutdown": False,
                "create_new_stage": True,
            },
            experience=str(kit) if args.headless else "",
        )
        try:
            report = release(
                json.loads(data), simulation_app, args.headless, args.angular_speed
            )
            report["input_sha256"] = hashlib.sha256(data).hexdigest()
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print("RAIL_TEST", report, flush=True)
        finally:
            simulation_app.close()


def release(spec, app, headless, angular_speed):
    import numpy as np
    from isaacsim.core.api import World
    from isaacsim.core.api.materials import PhysicsMaterial
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.prims import RigidPrim
    from pxr import UsdLux
    from scipy.spatial.transform import Rotation

    hz = 480
    angle = np.deg2rad(2.5)
    dt = 1 / hz
    world = World(
        stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=1 / 60, backend="numpy"
    )
    stage = app.context.get_stage()
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(250.0)
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(700.0)
    mat = PhysicsMaterial(
        "/World/Mat", static_friction=0.45, dynamic_friction=0.3825, restitution=0.0
    )
    obs = {b["name"]: b for b in spec["obstacles"]}
    z = obs["shelf"]["center"][2] + obs["shelf"]["size"][2] / 2
    size = np.array(spec["pouch_size"])
    thickness, _, height = size
    tcp = np.asarray(spec["tcp"])

    def pose(phase):
        return tcp[np.argmin(abs(tcp[:, 0] - spec["events"][phase])), 1:4]

    target = np.array(spec["pouch_center"]) + pose("release") - pose("close")
    # Pivot the pouch around its bottom midpoint. Keep its lowest edge at
    # the planned clearance. Initial pitch and velocity are mirrored.
    gap = target[2] - height / 2 - z
    corners = pouch_corners(spec)
    pivots = {}
    mass = 0.035
    if gap <= 0:
        raise ValueError("Need a release above the shelf")
    cases = []
    for side, sign in (("front", -1), ("rear", 1)):
        rot = Rotation.from_rotvec([0.0, sign * angle, 0.0])
        # For a forward pitch, the tip of the side seam hangs lower than the
        # pouch face. Match the initial *lowest* corner gap in every trial.
        mid_z = z + gap - rot.apply(corners + [0, 0, height / 2])[:, 2].min()
        pivots[side] = [*target[:2], mid_z]
        rail = obs[side + "_stop"]
        seam_y_max = target[1] + corners[8:, 1].max()
        rail_y_min = rail["center"][1] - rail["size"][1] / 2
        if rail_y_min - seam_y_max <= 0.0007:
            raise ValueError("Stops must leave the side seam unobstructed at release")
        rail_top = rail["center"][2] + rail["size"][2] / 2
        inner = sign * (rail["center"][0] - target[0]) - rail["size"][0] / 2
        # Exact side face interception at rail top for this pure Y-axis pitch.
        margin = (
            inner - (rail_top - mid_z) * np.tan(angle) - thickness / (2 * np.cos(angle))
        )
        if margin <= 0.0007:
            raise ValueError("Tilted release intersects rail or contact margin")
        center = pivots[side] + rot.apply([0.0, 0.0, height / 2])
        for supported in (False, True):
            # Identical poses, translated a metre apart to isolate each experiment.
            offset = np.array([float(len(cases)), 0.0, 0.0])
            prefix = "/World/Test" + str(len(cases))
            names = ["shelf", "back", "upper"] + (
                ["front_stop", "rear_stop"] if supported else []
            )
            for name in names:
                fixed = FixedCuboid(
                    prefix + name,
                    position=offset + obs[name]["center"],
                    scale=np.array(obs[name]["size"]),
                    size=1.0,
                    physics_material=mat,
                )
                fixed.set_rest_offset(0.0)
                fixed.set_contact_offset(0.00035)
            side_seam_body(stage, prefix + "Pouch", spec, center + offset, mass, rot)
            view = world.scene.add(
                RigidPrim(
                    prefix + "Pouch",
                    name="view" + str(len(cases)),
                    contact_filter_prim_paths_expr=[prefix + n for n in names],
                    max_contact_count=64,
                )
            )
            cases.append((side, supported, margin, view, []))
    world.reset()
    for side, _, _, view, _ in cases:
        # One initial perturbation. The pouch is free under gravity thereafter.
        sign = -1 if side == "front" else 1
        view.set_angular_velocities(
            np.array([[0.0, sign * angular_speed, 0.0]], dtype=np.float32)
        )
    for i in range(5 * hz):
        world.step(render=False)
        if not headless and i % 8 == 0:
            world.render()
        for _, _, _, view, rows in cases:
            # The rig has no floor. Stop sampling after the body descends
            # entirely below the shelf. There is no measured landing pose.
            if rows and rows[-1][-1] < z:
                continue
            pos, q = view.get_world_poses()
            r = Rotation.from_quat(np.roll(q[0], -1)).as_matrix()
            tilt = np.rad2deg(np.arccos(np.clip(r[2, 2], -1, 1)))
            heights = pos[0, 2] + corners @ r[2]
            bottom = float(heights.min())
            v = view.get_velocities()[0]
            forces = np.linalg.norm(view.get_contact_force_matrix(dt=dt)[0], axis=1)
            top = float(heights.max())
            rows.append(
                [
                    tilt,
                    bottom,
                    np.linalg.norm(v[:3]),
                    np.linalg.norm(v[3:]),
                    *forces,
                    top,
                ]
            )
    trials = []
    for side, supported, margin, _, rows in cases:
        a = np.asarray(rows)
        end = a[-hz:]
        dropped = bool(a[-1, -1] < z)
        side_index = 7 if side == "front" else 8
        hits = np.flatnonzero(a[:, side_index] > 0.001) if supported else []
        # An initial front tilt may rebound off the side seam and reach the
        # rear stop instead. Attribute contact to the actual physical stop.
        first_hits = {}
        for rail, column in (("front_stop", 7), ("rear_stop", 8)):
            impacts = np.flatnonzero(a[:, column] > 0.001) if supported else []
            first_hits[rail] = float((impacts[0] + 1) * dt) if len(impacts) else None
        lateral = float((end[:, side_index] > 0.001).mean()) if supported else 0.0
        shelf = float((end[:, 4] > 0.05).mean())
        settled = not dropped and bool(
            np.max(end[:, 2]) < 0.01 and np.max(end[:, 3]) < 0.1
        )
        upright = bool(
            end[:, 0].max() < 10
            and abs(end[:, 1] - z).max() < 0.004
            and shelf > 0.95
            and settled
        )
        trials.append(
            {
                "toward": side,
                "rails": supported,
                "initial_side_gap_m": margin if supported else None,
                "first_contact_by_stop_s": first_hits,
                "first_rail_contact_s": float((hits[0] + 1) * dt)
                if len(hits)
                else None,
                "rail_contact_fraction_last_s": None if dropped else lateral,
                "below_deck_at_s": float(len(a) * dt) if dropped else None,
                "shelf_contact_fraction_last_s": None if dropped else shelf,
                "final_bottom_z_m": None if dropped else a[-1, 1],
                "final_tilt_deg": None if dropped else a[-1, 0],
                "max_tilt_deg": a[:, 0].max(),
                "final_rail_force_N": None
                if dropped
                else a[-1, side_index]
                if supported
                else 0.0,
                "final_shelf_force_N": None if dropped else a[-1, 4],
                "max_speed_last_s_m_s": None if dropped else end[:, 2].max(),
                "max_angular_speed_last_s_rad_s": None if dropped else end[:, 3].max(),
                "settled": settled,
                "upright": upright,
                "below_deck": dropped,
            }
        )
    return {
        "model": "Isaac Sim 4.5, independent tilted release of a rigid pouch with a side seam",
        "motion_authorized": False,
        "duration_s": 5,
        "hz": hz,
        "mass_kg": mass,
        "initial_bottom_midpoint_m_by_direction": pivots,
        "initial_gap_m": gap,
        "initial_pitch_magnitude_deg": np.rad2deg(angle),
        "initial_angular_speed_rad_s": angular_speed,
        "shelf_z_m": z,
        "trials": trials,
        "both_directions_upright_with_stops": all(
            t["upright"] for t in trials if t["rails"]
        ),
    }


if __name__ == "__main__":
    main()
