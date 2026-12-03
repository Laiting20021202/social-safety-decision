"""Score complete paired Isaac trials, including rejected proposals and early stops."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


REGRESSION = (75133, 75253, 75377, 75511)
PROSPECTIVE = (80141, 80317, 80509, 80747)


def measured_transit(trace, bag=0):
    rows = [r for r in trace if r[1] == bag and r[2] == "carry"]
    if len(rows) < 6:
        return None
    t = np.array([r[0] for r in rows], dtype=float)/120
    q = np.array([r[3] for r in rows])
    dt = np.diff(t)[:,None]
    if np.any(dt<=0):
        raise ValueError("Non-advancing Isaac clock in measured trace")
    velocity = np.diff(q,axis=0)/dt
    acceleration = np.diff(velocity,axis=0)/((dt[1:]+dt[:-1])/2)
    return dict(duration_s=float(t[-1]-t[0]),max_speed_rad_s=float(abs(velocity).max()),
                rms_joint_acceleration_rad_s2=float(np.sqrt(np.mean(acceleration**2))))


def summarize(folder, seeds, method):
    runs = []
    for seed in seeds:
        report_path = folder / f"seed-{seed}.json"
        raw = report_path.read_bytes()
        data = json.loads(raw)
        if data["seed"] != seed or data.get("chunk_policy") != method:
            raise ValueError(f"Wrong policy/seed in {report_path}")
        if method and not data["moveit_planning"]:
            raise ValueError(f"Missing MoveIt service in {report_path}")
        bags = data["bag_results"]
        queries = data.get("learned_queries", [])
        planning = data.get("planning", [])
        carries = [q for q in queries if q["phase"] == "carry"]
        force = np.array([q["normal_force_n"] for q in carries])
        opening_force = [q["common_opening_force_n"] for q in queries if q.get("common_opening_force_n") is not None]
        camera_age = [q["prior_rgb_age_s"] for q in queries if "prior_rgb_age_s" in q]
        completed = [e for e in data["grip_events"] if e["event"] == "opening_verified"]
        cost = None
        trace_file = folder / f"seed-{seed}-trace.json"
        if trace_file.is_file():
            cost = measured_transit(json.loads(trace_file.read_text()))
        runs.append(dict(seed=seed,source_sha256=hashlib.sha256(raw).hexdigest(),passed=data["passed"],
            bags_issued=len(data["supply_events"]), final_audit_present=bool(bags),
            bags_qualified=sum(b["passed"] for b in bags),
            verified_releases=len(completed),failure=data["failure_reason"],
            failed_checks={str(b["bag"]):[k for k,v in b["checks"].items() if not v] for b in bags},
            arm_contacts=data.get("arm_fixture_or_self_contacts"),
            wrong_packet_contacts=data.get("unexpected_packet_contacts"),
            planning_methods=dict(Counter(p["method"] for p in planning)),
            planning_checks=sum(p["samples"] for p in planning),
            query_count=len(queries),common_opening_force_input_count=len(opening_force),
            common_opening_force_input_range_n=([min(opening_force),max(opening_force)] if opening_force else None),
            temporal_previous_image_age_range_s=([min(camera_age),max(camera_age)] if camera_age else None),
            nonempty_geometry_queries=sum(q["geometry_occupancy"]>0 for q in queries),
            minimum_mean_RGB_by_camera=(np.asarray([q["camera_mean_rgb"] for q in queries]).min(axis=0).tolist() if queries else None),
            observer=data.get("hand_observer"),
            visitor_contacts=data.get("visitor_contacts"),
            max_applied_joint_residual_rad=(max(np.linalg.norm(q["applied_delta_rad"]) for q in queries) if queries else None),
            carry_per_finger_normal_force_N_range=([force.min(axis=0).tolist(),force.max(axis=0).tolist()]
                                                   if force.size else None),
            first_carry=cost,inputs=data["inputs"]))
    return dict(full_success=sum(r["passed"] for r in runs),trials=len(runs),
                scenes_with_final_audit=sum(r["final_audit_present"] for r in runs),
                qualified_bags=sum(r["bags_qualified"] for r in runs),bag_denominator=3*len(runs),
                verified_releases=sum(r["verified_releases"] for r in runs),runs=runs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline",type=Path)
    p.add_argument("--rbf",type=Path)
    p.add_argument("--act",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=list(PROSPECTIVE))
    p.add_argument("--layout",choices=("original","near35mm"),default="original")
    p.add_argument("--development",action="append",nargs=2,metavar=("LABEL","DIRECTORY"),
                   help="Summarize complete matched diagnosis cohorts without learned chunks")
    p.add_argument("--empty-scene-physics",action="store_true",
                   help="Label learned mechanical ablation without the independent RGB-D guard")
    p.add_argument("--timing-case",action="append",nargs=2,metavar=("LABEL","DIRECTORY"),
                   help="Compare a single-seed ACT timing experiment, including aborted moves")
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.timing_case:
        if len(args.seeds)!=1:
            p.error("The timing study requires one matched seed")
        seed = args.seeds[0]
        cases = {}
        for label,directory in args.timing_case:
            folder = Path(directory)
            run = summarize(folder,[seed],"act")["runs"][0]
            data = json.loads((folder/f"seed-{seed}.json").read_text())
            trace = json.loads((folder/f"seed-{seed}-trace.json").read_text())
            run["all_carries"] = [measured_transit(trace,i) for i in range(3)]
            run["full_run_trace_s"] = (trace[-1][0]-trace[0][0])/120.
            run["physics_tick_limits"] = data.get("carry_dynamics",[])
            cases[label] = run
        args.out.write_text(json.dumps(dict(seed=seed, layout=args.layout,policy="ACT plus MoveIt",
            scope="Development on the 35 mm nearer, known-empty simulated scene. Speed and acceleration from 30 Hz measured joint positions. The opt-in carry additionally monitors peaks from physics velocities every 1/120 s.",
            timing="Physical simulation time excludes policy computation and planning. Early-stop durations are partial. Only compare complete carries and complete tasks.",
            cases=cases),indent=2,allow_nan=False)+"\n")
        return
    if args.development:
        result = dict(seeds=list(args.seeds),role="development regressions",
                      comparisons={label:summarize(Path(folder),args.seeds,None) for label,folder in args.development})
        args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        return
    if not all((args.baseline,args.rbf,args.act)):
        p.error("A paired evaluation needs --baseline, --rbf and --act")
    comparison = {name:summarize(getattr(args,name),args.seeds,None if name=="baseline" else name)
                  for name in ("baseline","rbf","act")}
    result = dict(seeds=list(args.seeds), layout=args.layout, physics_hz=120,
        independent_guard={"baseline":False, "learned":any(r["observer"] for r in comparison["act"]["runs"])},
        empty_scene_physics_ablation=args.empty_scene_physics,
        criterion="Original qualification.json, three supported packets, no unintended contacts and return to rest",
        scope="Transfer/return conditioned on live simulation observations. Nominal scripted pickup and shelf surface observations use simulator pose. Hand-free paired rollout.",
        predicted_actions="Eight future relative joint positions. The bounded interior of each chunk changes from the prediction. Task geometry preserves endpoints and the load loop controls the gripper.",
        comparability="ACT and multimodal RBF share the release policy, temporal head, MoveIt and limits. Baseline is the previous seam route on the same materials without these additions.",
        pressure="Reported normal contact impulses per physics step divided by its duration give N on each finger. True distributed pressure was unavailable during teaching.",
        timing="First carrying segment only, uniformly sampled measured joint positions at 30 Hz. Duration excludes computation during paused physics, does not measure real throughput.",
        comparison=comparison)
    if args.empty_scene_physics and any(r["observer"] for m in ("act","rbf") for r in comparison[m]["runs"]):
        raise ValueError("Guarded trials cannot be labelled an empty-scene ablation")
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
