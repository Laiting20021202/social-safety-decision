"""Single-pouch PhysX qualification. Run only with sim3d/run.sh inside Isaac 4.5."""

import hashlib
import json
import os
import traceback
from pathlib import Path
from types import ModuleType


def interruptible_carry(definitions):
    """Let the pinned study yield its superseded profile on the next tick.

    The original inner loop owns the phase clock. Its final hold step, grip,
    tracking and failure checks must finish before asking for a new profile.
    """
    marker = b"                for k in range(1, round(HZ * duration) + 1):\n"
    if definitions.count(marker) != 1:
        raise ValueError("Expected one pinned study motion loop")
    return definitions.replace(
        marker,
        b"                nominal_steps = round(HZ * duration)\n"
        + b'                max_steps = self.carry_steps(nominal_steps) if name == "carry" else nominal_steps\n'
        + b"                for k in range(1, max_steps + 1):\n"
        + b'                    if name == "carry":\n'
        + b"                        duration = self.carry_duration(duration)\n"
        + b"                        if k > round(HZ * duration):\n"
        + b"                            break\n"
        + b'                    if name == "carry" and self.carry_replaced():\n'
        + b"                        break\n",
    )


# This exact archived entry invokes main() even on import. Load the definitions
# without its CLI dispatch, preserving __file__ and all scene/physics defaults.
def physics_substeps():
    return 2 if os.environ.get("SIM_SCENE") == "hand-route" else 1


def integrate_ticks(definitions, steps):
    """Hold one controller sample across substeps and sum its contact impulses."""
    marker = b"        self.world.step(render=False)\n"
    if definitions.count(marker) != 1 or steps not in (1, 2):
        raise ValueError("Unexpected physics integration loop")
    return definitions.replace(marker, marker * steps)


def load_scene():
    src = Path("/task/isaac_trial.py")
    data = src.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "3fe2c2f8876ddd4b989ce9c39a7afb1df25ecb8b53426fc07fe2b25d280ff6d9"
    ):
        raise ValueError("Expected the ca52181 Isaac 4.5 study")
    module = ModuleType("study")
    module.__file__ = str(src)
    definitions, sep, _ = data.partition(b"\ntry:\n    main()\n")
    if not sep:
        raise ValueError("Study CLI changed")
    if (
        os.environ.get("SIM_SCENE") == "hand-route"
        and os.environ.get("SIM_REBUILD_CLOCK", "immediate") == "immediate"
    ):
        definitions = interruptible_carry(definitions)
    definitions = integrate_ticks(definitions, physics_substeps())
    exec(compile(definitions, str(src), "exec"), vars(module))  # noqa: S102 - SHA-256 pinned study entry above
    return module


def row_outcome(report):
    """Count adjacent pouch support separately from collisions and final row quality."""
    from shelf_stability import supporting_pouch

    contacts = set(map(tuple, report.get("shelved_bag_support_contacts", [])))
    for phase in report.get("phases", []):
        active = phase["bag"]
        for pair, count in phase.get("contacts", {}).items():
            earlier = supporting_pouch(active, pair)
            if count and earlier is not None:
                contacts.add((active, phase["phase"], earlier))
    bags = report["bag_results"]
    stable = (len(bags) == 3 and [r["bag"] for r in bags] == [1, 2, 3]
              and all(r["checks"]["stable"] and r["checks"]["deck_load"] for r in bags))
    aligned = (report["row_order_and_spread_passed"]
               and all(all(row["checks"][key] for key in
                           ("bottom", "side_tilt", "lean", "facing", "row_y")) for row in bags))
    success = bool(report["passed"] and stable and aligned and not report["failure_reason"]
                   and not report["unexpected_packet_contacts"]
                   and not report["arm_fixture_or_self_contacts"] and not report["visitor_contacts"])
    return dict(placement_completed=success, row_stable=bool(stable),
                row_aligned=bool(aligned), bag_support_contacts=sorted(contacts),
                previous_pouch_contacts=report.get("previous_pouch_contacts", []))


def run(lab):
    np, args = lab.np, lab.args
    rate = int(os.environ["SIM_RATE"])
    if rate not in (1, 3, 4):
        raise ValueError("Unsupported simulation speed")
    settings = lab.carb.settings.get_settings()
    settings.set_int("/rtx/post/aa/op", 0)
    settings.set_bool("/rtx/post/motionblur/enabled", False)
    world = lab.World(
        stage_units_in_meters=1.0, physics_dt=1 / (lab.HZ * physics_substeps()), rendering_dt=1 / lab.HZ
    )
    (seed,) = args.seeds
    mode = os.environ["SIM_SCENE"]
    if mode == "hand-capture":
        from sim3d.hand_capture import run as capture_hands

        capture_hands(lab, world, seed)
        return
    if mode in ("stock", "integrated", "dual-audit"):
        if rate != 1:
            raise ValueError("The three-pouch reference runs at 1x")
        args.motion_policy, args.grip_policy = "seam", "adaptive"
        if mode == "dual-audit":
            # The visual branch must brace against the measured previous pouch
            # before release; a correct deck height alone does not support it.
            args.motion_policy = "supported"
            args.visual_servo = True
        trial = lab.Trial(world, seed, True)
        if mode == "dual-audit":
            from sim3d.fixtures import write

            if trial.on_shelf:
                raise ValueError("Expected the authored empty initial shelf")
            write(
                args.out / "model", trial.fixture, trial.nominal[0].centre, lab.SOURCE_Z
            )
        observer = None
        rgb_adapter = None
        if mode in ("integrated", "dual-audit"):
            from sensor import Gate
            from stock_scene import Stock

            observer = Stock(lab, trial, Gate(lab, trial))
        try:
            if observer is not None:
                observer.approve_views()
                observer.install()
                observer.observe()
                if mode == "dual-audit":
                    from rgb_stock import install

                    rgb_adapter = install(lab, trial, observer)
            trial.run()
        except Exception:
            trial.close()
            raise
        finally:
            if observer is not None:
                observer.close()
                (args.out / "left-views-history.json").write_text(
                    json.dumps(observer.views, indent=2)
                )
            if rgb_adapter is not None:
                (args.out / "rgb-events.json").write_text(
                    json.dumps(rgb_adapter.events, indent=2)
                )
        report = json.loads((args.out / f"seed-{seed}.json").read_text())
        summary = {
            "seed": seed,
            "scene": mode,
            "speed": rate,
            "physics_passed": report["passed"],
            **row_outcome(report),
            "bag_results": report["bag_results"],
            "materials": [
                {"bag": i + 1, "seed": seed * 10 + i, **packet.spec}
                for i, packet in enumerate(trial.packets)
            ],
            "row_y_spread_m": report["row_y_spread_m"],
            "failure": report["failure_reason"],
            "left_views": observer.views if observer else [],
            "vision_authority": "monitor only" if observer else "none",
            "scoring": "original three-pouch PhysX study",
        }
        if observer:
            summary.update(image_frames=observer.frame, probes=observer.previous_probe)
            summary["physics_passed"] &= any(
                item["lift_m"] >= 0.080 for item in observer.views
            )
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        print("STOCK_RESULT", json.dumps(summary), flush=True)
        return
    trial = lab.Trial(
        world, seed, mode in ("hand", "detour", "vase", "handoff", "hand-route")
    )
    trial.dest = trial.dest[:1]
    from film import Film
    from sensor import Gate

    if mode == "hand-route":
        from sim3d.fixtures import write
        from sim3d.hand_gate import HandGate
        from sim3d.stock_scene import Stock

        write(args.out / "model", trial.fixture, trial.nominal[0].centre, lab.SOURCE_Z)
        gate = HandGate(lab, trial)
        trial.carry_replaced = lambda: gate.pending is not None
        from tracking import TRANSIT_RATE

        trial.carry_steps = lambda n: round((n + 0.5) / TRANSIT_RATE) if gate.ros else n
        trial.carry_duration = lambda duration: active["profile"].duration if gate.ros else duration
        observer = Stock(lab, trial, gate)
        mount_path = Path("/wrist-mount-input.json")
        observer.approve_views(
            json.loads(mount_path.read_text()) if mount_path.is_file() else None
        )
        observer.observe()
        observer.close()
        gate.observer = observer
        (args.out / "left-views-history.json").write_text(
            json.dumps(observer.views, indent=2)
        )
    else:
        gate = Gate(lab, trial) if mode not in ("baseline", "teach") else None
    film = Film(lab, trial, mode == "teach")
    if mode == "hand-route":
        film.semantic_observer = gate.measure_pouch
    original, reference = lab.phases, lab.reference
    timings = {}
    stress, applied = {}, {}
    if Path("/tracking.jsonl").is_file():
        from residuals import install

        drive = gate.drive if mode == "hand-route" and gate.ros else None
        stress, applied = install(lab, trial, timings, Path("/tracking.jsonl"), drive=drive)
    active = {}
    phase_ticks = []
    clock = (
        os.environ.get("SIM_REBUILD_CLOCK", "immediate")
        if mode == "hand-route"
        else None
    )

    def approach(path, grip):
        from empty_return import gaps

        # The open palm starts beside the trunk. Clear the right shoulder
        # before bending the elbow. Keep the registered pickup endpoint.
        first, via, last = path
        out = first.copy()
        out[1] += 0.065
        for offset in (0.08, 0.10, 0.12, 0.14, 0.16, 0.18):
            raised = via.copy()
            raised[1] += offset
            candidate = np.vstack([first, out, raised, last])
            p = lab.Profile(
                [*first, grip],
                [[*q, grip] for q in candidate[1:]],
                arm_rate=lab.taught_arm_rate("right_approach"),
            )
            probes = p.curve(np.linspace(0, p.duration, 401))[:, :7]
            if (probes < arm.lower).any() or (probes > arm.upper).any():
                continue
            gap = np.array([max(gaps(arm.fk(q))) for q in probes])
            if gap.min() >= 0 and gap[50:].min() >= 0.030:
                return candidate
        raise ValueError("No shoulder arc with torso clearance")

    arm = trial.arm

    def interpolate(path):
        if active and active["path"] is path:
            p = active["profile"]
            if gate and trial.phase == "carry":
                return gate.command(p)
            def target(u):
                if mode == "hand-route" and gate.ros:
                    gate.drive.follow(p, u * p.duration)
                return p.curve(u * p.duration)[:-1]

            return target
        return reference(path)

    def controlled(
        policy, arm, current, source, slot, index, surface, release_model, **kwargs
    ):
        # Use the same registered white-table pickup as the native player.
        # The settled object pose remains available only to the scoring code.
        feed = json.loads((lab.grip_dir / "taught-route.json").read_text())["packets"][
            0
        ]
        mark = lab.Target(
            np.asarray(feed["feed_center_m"]), np.asarray(feed["feed_rotation"])
        )
        kwargs["measured_joints"] = lambda: trial.robot.get_joint_positions()[
            trial.ri
        ].copy()
        prior = None
        retreat = None
        rise = None
        measure = film
        if mode == "hand-route":
            kwargs["registered_row_y"], measure = film.register_stroke(float(slot.centre[1]))
        for name, path, grip, duration in original(
            policy, arm, current, mark, slot, index, measure, release_model, **kwargs
        ):
            active.clear()
            if name in ("open", "withdraw") and not film.teach:
                # The study's supported withdrawal aperture leaves the
                # seam clear of the pads as the compressed film expands.
                grip = 0.040
            if gate and gate.fixed and name == "withdraw":
                # Clear the newly released film before rotating the open hand.
                # Continue along the same withdrawal axis, then approach the
                # seam from the collision-checked free-hand connection.
                tip = arm.fk(path[-1])
                shifted = tip[:3, 3] - 0.075 * tip[:3, 2]
                retreat = arm.ik(shifted, tip[:3, :3], path[-1])
                if np.linalg.norm(arm.fk(retreat)[:3, 3] - shifted) > 0.004:
                    raise ValueError("Unable to withdraw safely before turning")
                path = np.vstack([path, retreat])
            if gate and gate.fixed and name in ("face_shelf", "clear_shelf"):
                prior = path
                continue
            if prior is not None:
                if name not in ("lower_open_fingers", "return_wrist"):
                    raise ValueError("Unexpected free hand transition")
                # Reconnect both directions around the fixed clutter. Keep
                # the seam contact endpoints and never recycle a loaded plan.
                path = np.vstack([prior, path[1:]])
                if retreat is not None:
                    if name == "return_wrist":
                        path[-1] = retreat
                    else:
                        path[0] = retreat
                prior = None
                width = max(grip, float(trial.q[trial.grip].mean()))

                def empty(knots, width=width):
                    return lab.Profile(
                        [*knots[0], width],
                        [[*q, width] for q in knots[1:]],
                        arm_rate=lab.taught_arm_rate("clear_shelf"),
                        rate=rate,
                        stop_at_knots=True,
                    )

                p = empty(lab.compact(path))
                new = gate.recheck(
                    p.curve(np.linspace(0, p.duration, 401)), loaded=False
                )
                if new is not None:
                    path = np.asarray(new)
                    p = empty(path)
                active.update(path=path, profile=p)
                duration = p.duration
            if name in ("approach", "carry"):
                if name == "approach" and not film.teach:
                    path = approach(path, grip)
                stage = {"approach": "right_approach", "carry": "carry_to_shelf"}[name]
                knots = lab.compact(path)
                p = lab.Profile(
                    [*knots[0], grip],
                    [[*q, grip] for q in knots[1:]],
                    rate=rate,
                    arm_rate=lab.taught_arm_rate(stage),
                    stop_at_knots=name == "carry",
                )
                if name == "carry" and gate and mode in ("detour", "vase"):
                    nominal = p.curve(np.linspace(0, p.duration, 41))
                    np.savez(
                        args.out / "carry-nominal.npz",
                        tcp=[arm.fk(q[:-1])[:3, 3] for q in nominal],
                    )
                    new = gate.recheck(p.curve(np.linspace(0, p.duration, 401)))
                    if new is None:
                        raise RuntimeError(
                            "Static obstruction did not change the carry"
                        )
                    path = np.asarray(new)
                    p = lab.Profile(
                        [*path[0], grip],
                        [[*q, grip] for q in path[1:]],
                        rate=rate,
                        arm_rate=lab.taught_arm_rate(stage),
                        stop_at_knots=True,
                    )
                    trial.hold(0.15)
                active.update(path=path, profile=p)
                duration = p.duration
                timings[name] = {
                    "command_s": duration,
                    "native_s": duration * rate,
                    "peak_error_rad": 0.0,
                    "peak_speed_rad_s": 0.0,
                }
                np.savez(
                    args.out / (name + ".npz"),
                    path=p.curve(np.linspace(0, duration, 401)),
                    tcp=np.array(
                        [
                            trial.arm.fk(q[:-1])[:3, 3]
                            for q in p.curve(np.linspace(0, duration, 41))
                        ]
                    ),
                )
            begin = trial.tick
            phase_ticks.append({"tick": begin, "phase": name})
            yield name, path, grip, duration
            if mode == "hand-route" and name == "level_with_facing":
                rise = path.copy()
            if mode == "hand-route" and name == "unload_for_inspection":
                if rise is None or not np.allclose(path[-1], rise[-1]):
                    raise RuntimeError("No connected return path for print inspection")
                for step in film.inspect_unloaded(rise):
                    phase_ticks.append({"tick": trial.tick, "phase": step[0]})
                    yield step
            if gate and name == "carry":
                if mode == "hand-route":
                    from sim3d.hand_gate import checked_replacements
                    replacements = checked_replacements(gate)
                else:
                    replacements = range(3)
                for _ in replacements:
                    if gate.pending is None:
                        break
                    if mode == "hand-route":
                        gate.stop_events[-1]["rebuild_tick"] = trial.tick
                    path = np.array(gate.pending)
                    gate.pending = None
                    path[0] = trial.robot.get_joint_positions()[trial.ri]
                    p = lab.Profile(
                        [*path[0], grip],
                        [[*q, grip] for q in path[1:]],
                        rate=rate,
                        arm_rate=lab.taught_arm_rate(stage),
                        stop_at_knots=True,
                    )
                    active.update(path=path, profile=p)
                    # Each replacement is re-observed and checked on its own clock.
                    yield name, path, grip, p.duration
                if gate.pending is not None:
                    raise RuntimeError("Unable to stabilize the new route")
            if name in timings:
                timings[name]["elapsed_s"] = (trial.tick - begin) / lab.HZ
                if name == "carry":
                    # Let the flexible film and the measured joints settle
                    # before estimating the alignment and release pose.
                    trial.hold(0.35)

    step = trial.step
    telemetry = (args.out / "telemetry.jsonl").open("w", buffering=1)

    def measured():
        if mode == "hand-route":
            gate.update_actors(trial.tick)
        elif gate and gate.hand:
            gate.hand.step(trial.tick)
        step()
        if trial.tick % 12 == 0:
            q = trial.robot.get_joint_positions()
            telemetry.write(
                json.dumps(
                    {
                        "tick": trial.tick,
                        "phase": trial.phase,
                        "q": np.r_[
                            q[trial.li],
                            q[trial.ri],
                            q[trial.grip].mean(),
                            q[trial.lgrip].mean(),
                        ].tolist(),
                    }
                )
                + "\n"
            )
        if trial.phase in timings:
            info = timings[trial.phase]
            err = abs(trial.robot.get_joint_positions()[trial.ri] - trial.q[trial.ri])
            speed = abs(trial.robot.get_joint_velocities()[trial.ri])
            info["peak_error_rad"] = max(info["peak_error_rad"], float(err.max()))
            info["peak_speed_rad_s"] = max(info["peak_speed_rad_s"], float(speed.max()))

    trial.step = measured
    lab.phases, lab.reference = controlled, interpolate
    try:
        trial.run()
    except (RuntimeError, ValueError) as exc:
        # Kit's teardown can skip VideoWriter cleanup after an exception.
        # A stopped episode is still evidence and should be watchable.
        trial.close()
        if not gate:
            raise
        partial = {
            "physics_passed": False,
            "placement_completed": False,
            "failure": str(exc),
            "scene": mode,
            "seed": seed,
            "speed": rate,
            "robot_authorized": False,
            "hand_cycles": gate.hand.cycle if gate.hand else 0,
            "hand_samples": gate.hand_samples,
            "hand_misses": gate.hand_misses,
            "human_actions": gate.hand.events if gate.hand else [],
            "human_contact_pairs": sorted(trial.visitor_contacts),
            "prop_contacts": sorted(
                k
                for k in trial.contacts
                if "VisitorVase" in k or "VisitorItem" in k or "VisitorCube" in k
            ),
            "observations": gate.events,
            "stops": getattr(gate, "stop_events", []),
            "tracking_retiming": getattr(gate, "retiming", []),
            "replay_error_rad": stress,
            "applied_error_rad": applied,
            "hand_scenario": getattr(gate, "scenario", None),
            "segments": timings,
            "phase_ticks": phase_ticks,
            "rebuild_clock": clock,
            "placement_inspections": film.inspections,
        }
        (args.out / "summary.json").write_text(json.dumps(partial, indent=2))
        print("SINGLE_RESULT", json.dumps(partial), flush=True)
        return
    finally:
        telemetry.close()
    report = json.loads((args.out / f"seed-{seed}.json").read_text())
    prop_contacts = [
        k
        for k in report["contact_pairs"]
        if any(token in k for token in ("VisitorCube", "VisitorVase", "VisitorItem"))
    ]
    visitor_contacts = [
        k
        for k in report["contact_pairs"]
        if "VisitorHand" in k or "VisitorOtherHand" in k
    ]
    # The original study explicitly requires three supply events. Keep that
    # report untouched and evaluate all applicable checks for one bag here.
    ok = (
        len(report["supply_events"]) == len(report["bag_results"]) == 1
        and report["supply_events"][0]["long_edge_on_table"]
        and report["bag_results"][0]["passed"]
        and not report["failure_reason"]
        and not report["unexpected_packet_contacts"]
        and not report["arm_fixture_or_self_contacts"]
        and not prop_contacts
        and not visitor_contacts
        and report["return_joint_max_error_rad"]
        < trial.limits["maximum_return_joint_error_rad"]
    )
    if mode in ("detour", "vase"):
        ok = ok and any(e["loaded"] and e["action"] == "reroute" for e in gate.events)
    if mode in ("withdraw", "clear", "detour", "vase"):
        ok = ok and gate.tested and any(e["action"] == "proceed" for e in gate.events)
    if mode == "hand":
        ok = ok and gate.hand_samples >= 6 and not gate.hand_misses
    if mode == "handoff":
        ok = (
            ok
            and gate.hand_samples >= 3
            and not gate.hand_misses
            and gate.hand.completed
        )
    if mode == "hand-route" and gate.scenario != "clear":
        ok = ok and any(
            stop.get("initial_rad_s", 0.0) > 0.045
            and "settled_tick" in stop
            and "resume_tick" in stop
            for stop in gate.stop_events
        )
    result = {
        "seed": seed,
        "speed": rate,
        "scene": mode,
        "prop_contacts": prop_contacts,
        "human_contact_pairs": visitor_contacts,
        "hand_cycles": gate.hand.cycle if gate and gate.hand else 0,
        "hand_samples": gate.hand_samples if gate else 0,
        "hand_misses": gate.hand_misses if gate else 0,
        "human_actions": gate.hand.events if gate and gate.hand else [],
        "segments": timings,
        "physics_passed": ok,
        "placement_completed": bool(report["bag_results"][0]["passed"]),
        "arm_contacts": report["arm_fixture_or_self_contacts"],
        "unexpected_contacts": report["unexpected_packet_contacts"],
        "failure": report["failure_reason"],
        "checks": report["bag_results"][0]["checks"],
        "placement_observer": "training"
        if film.teach
        else "FK and calibrated band template with RGB shelf registration",
        "phase_ticks": phase_ticks,
        "rebuild_clock": clock,
        "placement_inspections": film.inspections,
        "robot_authorized": False,
        "replay_error_rad": stress,
        "applied_error_rad": applied,
        "observations": gate.events if gate else [],
        "stops": getattr(gate, "stop_events", []),
        "tracking_retiming": getattr(gate, "retiming", []),
        "hand_scenario": getattr(gate, "scenario", None),
    }
    if ok and film.teach:
        (args.out / "film-prior.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "rate": rate,
                    "inputs": report["inputs"],
                    "examples": film.examples,
                },
                separators=(",", ":"),
            )
        )
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print("SINGLE_RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    scene = load_scene()
    try:
        run(scene)
    except Exception as exc:
        traceback.print_exc()
        (scene.args.out / "summary.json").write_text(
            json.dumps(
                {
                    "physics_passed": False,
                    "failure": str(exc),
                    "robot_authorized": False,
                    "seed": scene.args.seeds[0],
                    "speed": int(os.environ["SIM_RATE"]),
                    "scene": os.environ["SIM_SCENE"],
                },
                indent=2,
            )
        )
        raise
    finally:
        scene.simulation_app.close()
