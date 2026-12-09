"""Aggregate all predeclared Isaac scenes and retain failures and contact evidence."""

import argparse
import hashlib
import json
from pathlib import Path


def verify_nominal_grip(data):
    """Accept historical nominal rollouts or the current undisturbed feedback policy."""
    inputs = data["inputs"]
    if not ({"condition", "grip_policy"} & data.keys() or "grip_response_sha256" in inputs):
        return
    if (data.get("condition"), data.get("grip_policy")) != ("nominal", "adaptive"):
        raise ValueError("Nominal qualification requires the undisturbed adaptive grip policy")
    task = Path(__file__).resolve().parent
    hardware = task.parents[1] / "hardware/retail_grasp"
    sources = {
        "grip_response_sha256": hardware / "grip-response.json",
        "response_code_sha256": hardware / "grip_response.py",
        "grip_code_sha256": hardware / "grip.py",
        "tracking_sha256": hardware / "tracking.py",
        "native_profile_sha256": hardware / "trajectory_profile.py",
        "native_export_sha256": task / "export_native.py",
        "transport_sha256": task / "transport_feedback.py",
        "trial_sha256": task / "isaac_trial.py",
    }
    for name, source in sources.items():
        if inputs.get(name) != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError(f"Nominal recording fingerprint differs for {name}")


def summarize(definition, report_dirs, model, release_model):
    config = json.loads(definition.read_text())
    seeds = config["qualification_seeds"]
    if set(config["development_seeds"]) & set(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Development and qualification scenes must be distinct")
    expected = {
        name: hashlib.sha256(file.read_bytes()).hexdigest()
        for name, file in [
            ("rollout_sha256", Path(__file__).with_name("rollout.py")),
            ("policy_sha256", model),
            ("release_calibration_sha256", release_model),
            ("limits_sha256", definition),
        ]
    }
    episodes = []
    shared_inputs = None
    for seed in seeds:
        paths = [
            p / f"seed-{seed}.json"
            for p in report_dirs
            if (p / f"seed-{seed}.json").is_file()
        ]
        if len(paths) != 1:
            raise ValueError(
                f"Expected exactly one report for seed {seed}, found {len(paths)}"
            )
        data = json.loads(paths[0].read_text())
        if data.get("seed") != seed:
            raise ValueError("Filename and reported scene seed disagree")
        verify_nominal_grip(data)
        if shared_inputs is None:
            shared_inputs = data["inputs"]
        elif data["inputs"] != shared_inputs:
            raise ValueError("Qualification reports were recorded with different configurations")
        if any(
            data.get("inputs", {}).get(key) != value for key, value in expected.items()
        ):
            raise ValueError(
                f"Scene {seed} used different models or qualification settings"
            )
        episode = {
            k: v
            for k, v in data.items()
            if k not in ("contact_pairs", "phases", "parameters", "inputs")
        }
        episode["materials"] = data.get("parameters", {}).get("materials", [])
        episode["raw_report_sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
        episodes.append(episode)
    return dict(
        runtime="Isaac Sim 4.5.0 / PhysX / 120 Hz",
        geometry="7 spring-linked filled bands, one packet on long edge at a time",
        **expected,
        qualification=config,
        episodes_passed=sum(e["passed"] for e in episodes),
        episodes_tested=len(seeds),
        packets_lifted_at_lower_grip=sum(
            all(b["checks"][key] for key in ("pinch", "filled_lower_grip", "lift"))
            for e in episodes for b in e["bag_results"]
        ),
        packets_passing_individual_checks=sum(
            b["passed"] for e in episodes for b in e["bag_results"]
        ),
        packets_requested=3 * len(seeds),
        episodes=episodes,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--definition",
        type=Path,
        default=Path(__file__).with_name("qualification.json"),
    )
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--release-model", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("report_dirs", type=Path, nargs="+")
    a = cli.parse_args()
    report = summarize(
        a.definition,
        a.report_dirs,
        a.model,
        a.release_model or a.model.with_name("release-calibration.json"),
    )
    a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["episodes_passed"], "/", report["episodes_tested"], "full episodes")
