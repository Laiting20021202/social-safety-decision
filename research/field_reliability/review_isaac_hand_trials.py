"""Apply the experiment's hand-stop criterion to the saved trial measurements."""

import argparse
import csv
import json
from pathlib import Path


def hand_endpoint(metrics):
    if metrics["condition"] != "outside":
        return metrics.get("endpoint_passed")
    if metrics.get("missing_topics") or metrics.get("analysis_error") or not metrics.get("visitor"):
        return None
    return bool(
        (metrics.get("hand_approach") or {}).get("timing_verified")
        and (metrics.get("arm_speed_scale", 1.) == 1. or metrics.get("arm_speed_verified") is True)
        and metrics.get("localized_3d_green_with_motion")
        and metrics.get("carry_complete")
        and not metrics.get("first_stop_command")
        and not metrics.get("contacts")
    )


def review(archive, destination, annotations_file=None):
    annotations = json.loads(annotations_file.read_text()) if annotations_file else {}
    with (archive / "trial-results.csv").open(newline="") as source:
        entries = list(csv.DictReader(source))
    if not entries:
        raise ValueError("No formal trial measurements were saved")

    for entry in entries:
        measurements = json.loads((archive / entry["id"] / "metrics.json").read_text())
        endpoint = hand_endpoint(measurements)
        completed = measurements["completed"]
        success = endpoint is True and completed
        entry["hand_endpoint"] = endpoint
        entry["success"] = success
        if success:
            entry["reason"] = ""
        elif entry["reason"] == "camera observation gap":
            if not measurements.get("localized_3d_green_with_motion"):
                entry["reason"] = "no same-exposure 3D hand localization during clear motion"
            elif not measurements.get("carry_complete"):
                entry["reason"] = "remaining carry route not completed"
            elif not completed:
                entry["reason"] = "take, place and return not completed"
            else:
                entry["reason"] = "the expected sweep and motion endpoint did not occur"

        annotation = annotations.get(entry["id"], {})
        if not success and "failure_reason" in annotation:
            entry["reason"] = annotation["failure_reason"]
        gaps = measurements.get("image_gap_holds", [])
        notes = []
        if gaps:
            notes.append(f"雙相機影像延遲，保護暫停 {len(gaps)} 次")
        if "observation" in annotation:
            notes.append(annotation["observation"])
        entry["observation_note"] = "。".join(notes)

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)
    temporary.replace(destination)
    print(f"{len(entries)} trials scored, {sum(entry['success'] for entry in entries)} passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--annotations", type=Path, help="Optional trial notes from manual audit")
    args = parser.parse_args()
    review(args.archive, args.destination, args.annotations)
