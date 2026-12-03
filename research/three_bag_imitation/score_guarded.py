"""Collect hand, RGB-D outage and load verification results from Isaac trial records."""
import argparse
import hashlib
import json
from pathlib import Path

from compare_stocking import summarize


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def visitor_run(folder, mode, seed, policy="act"):
    source = folder / f"seed-{seed}.json"
    trial = json.loads(source.read_text())
    if (trial.get("visitor") != mode or trial["seed"] != seed or not trial["hand_observer"]
            or not trial["moveit_planning"] or trial["chunk_policy"] != policy):
        raise ValueError("Visitor report does not match the requested guarded trial")
    holds = [e for e in trial["withdrawal_events"] if e["phase"] != "settle"]
    if not holds:
        raise ValueError("The injected condition never interrupted the transfer")
    clearance = None
    if mode != "depth_gap":
        measured = json.loads((folder/"clearance.json").read_text())
        if measured["physics_hz"] != 120 or measured["samples"] < 120:
            raise ValueError("Incomplete independent robot / hand triangle distance record")
        clearance = dict(**measured, trace_sha256=digest(folder/f"seed-{seed}-visitor.npz"))
    return dict(mode=mode, seed=seed, rendering_video=(folder/f"seed-{seed}-raw.mp4").is_file(),
                trial_sha256=digest(source), source_inputs=trial["inputs"],
                physics_hz=120, depth_backdrop=trial.get("depth_backdrop",False),
                completed=trial["passed"], reason=trial["failure_reason"],
                verified_openings=sum(e["event"]=="opening_verified" for e in trial["grip_events"]),
                qualified_pouches=sum(b["passed"] for b in trial["bag_results"]),
                row_y_spread_m=trial.get("row_y_spread_m"), visitor_contacts=trial["visitor_contacts"],
                hand_mesh_clearance=clearance, measured_holds=holds,
                observed_state_changes=trial["hand_observer"]["events"],
                maximum_observation_wall_s=trial["hand_observer"]["max_render_and_observer_wall_s"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    modes = p.add_subparsers(dest="command",required=True)
    v = modes.add_parser("visitor")
    v.add_argument("--case",action="append",nargs=2,metavar=("MODE","FOLDER"),required=True)
    v.add_argument("--seed",type=int,required=True)
    c = modes.add_parser("camera")
    c.add_argument("--layout",action="append",nargs=3,metavar=("NAME","FIXTURE","FOLDER"),required=True)
    c.add_argument("--seed",type=int,required=True)
    t = modes.add_parser("transfer")
    t.add_argument("--rbf",type=Path,required=True)
    t.add_argument("--act",type=Path,required=True)
    t.add_argument("--seeds",nargs="+",type=int,required=True)
    args=p.parse_args()
    if args.command=="visitor":
        report=dict(scene="Original rack, simulated OpenArm V10, two rendered RGB-D streams, active guarded ACT and MoveIt.",
                    challenge="One reaching sleeve and hand, a shallower fingertip entry, or 1.5 s of missing fixed-left depth on the first carry.",
                    measurement="Per-tick recorded PhysX joint positions and kinematic visitor mesh; independent FCL surface-to-surface distance over the recorded interval. The attached pouch is audited separately via simulator contacts. Wall latency includes rendering and analysis while simulation time is paused.",
                    runs=[visitor_run(Path(folder),mode,args.seed) for mode,folder in args.case])
    elif args.command=="camera":
        layouts=[]
        for label, fixture, folder in args.layout:
            trial=visitor_run(Path(folder),"withdraw",args.seed,policy=None)
            if trial["source_inputs"]["fixture_sha256"] != digest(Path(fixture)):
                raise ValueError("Recorded camera calibration differs from the fixture supplied")
            pose=json.loads(Path(fixture).read_text())["left_base_from_optical"]
            layouts.append(dict(label=label,left_base_from_optical=pose,trial=trial))
        report=dict(seed=args.seed, policy="Taught seam carry with MoveIt and dual RGB-D monitoring.",
                    intervention="Only the left camera pose changes. Same original shelf and materials, simulated matte backdrops, deep hand reach followed by full withdrawal. Coordinates are in the V10 base frame in metres.",
                    layouts=layouts)
    else:
        results={}
        for method in ("rbf","act"):
            folder=getattr(args,method)
            scored=summarize(folder,args.seeds,method)
            for row in scored["runs"]:
                trial=json.loads((folder/f"seed-{row['seed']}.json").read_text())
                if not trial.get("verify_transfer") or not trial["hand_observer"] or trial["visitor"] is not None:
                    raise ValueError("Expected a human-free scene with active monitoring and transfer verification")
                row["grip_verifications"]=[e for e in trial["grip_events"] if e["event"]=="verified_loaded_transfer"]
            results[method]=scored
        report=dict(seeds=args.seeds, fixture="original", scene="No simulated visitor. Both RGB-D guards active.",
                    method="Pause early in the carry, verify stationary joints, bilateral force within 30% of lift reference for 0.5 s, and fresh paired camera observations. Replan from the measured joint pose.",
                    comparison=results)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
