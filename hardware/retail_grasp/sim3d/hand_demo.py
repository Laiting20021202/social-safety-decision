"""Render Isaac footage alongside the observed pointmap and checked route."""

import argparse
import json
import subprocess
import sys
import tempfile
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

RETAIL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RETAIL), str(RETAIL / "single")]

from safety_replay import SafetyReplay, assets_path


def caption(im, text, xy, scale=0.55, color=(235, 232, 225)):
    cv2.putText(im, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def frame_overlay(frame, canvas, sample, panel, result, tick, phase):
    canvas[:] = (31, 27, 23)
    canvas[:512, :800] = frame[:, :800]
    canvas[:, 800:] = panel
    cv2.rectangle(canvas, (0, 0), (799, 38), (39, 31, 24), -1)
    scenario = "HUMAN INTRUSION" if result["scene"] == "hand" else "OBSTACLE DETOUR"
    caption(canvas, f"OPENARM V10   /   {scenario} AND PLACEMENT", (17, 26), 0.67)
    if sample is None:
        caption(canvas, "Approach and grasp at the registered pickup", (432, 559))
        return
    item, image = sample
    canvas[514:739, :400] = image
    green, yellow = (115, 223, 104), (91, 194, 255)
    elapsed = (tick - item["tick"]) / 120
    fresh = elapsed < 0.8
    badge = green if item["action"] == "proceed" else yellow
    if fresh:
        for x, y, X, Y in item.get("hand_boxes", []):
            p = round(x * 0.625), 514 + round(y * 0.625)
            q = round(X * 0.625), 514 + round(Y * 0.625)
            cv2.rectangle(canvas, p, q, badge, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 514), (399, 544), (39, 31, 24), -1)
    caption(canvas, f"CHEST RGB   /   EXPOSURE {item['seq']:02d}", (12, 535))
    age = "LAST CHECKED 3D SCENE" if not fresh else "CHECKED 3D SCENE"
    caption(canvas, age, (420, 551), 0.62)
    caption(
        canvas,
        f"Observation at {item['tick'] / 120:.2f} s   |   Isaac {tick / 120:.2f} s",
        (420, 578),
    )
    caption(canvas, f"3D inference {item['inference_ms']:.0f} ms", (420, 607))
    caption(canvas, f"Processing {item['response_ms']:.0f} ms wall time", (420, 633))
    caption(canvas, phase.replace("_", " ").upper(), (420, 663), 0.62)
    inspections = result.get("placement_inspections", [])
    latest = next((v for v in reversed(inspections) if v["tick"] <= tick), None)
    if latest is not None:
        reading = (
            f"RGB facing {latest['facing_deg']:+.1f} deg  |  {latest['rms_px']:.2f} px fit"
            if latest["accepted"]
            else "RGB placement estimate unavailable"
        )
        caption(canvas, reading, (420, 687))
    caption(
        canvas,
        f"{result['speed']}x nominal carry command",
        (420, 710),
    )


def render(folder, output):
    # The pinned Isaac scene writes a video frame every eight 120 Hz ticks.
    source = next(folder.glob("seed-*-raw.mp4"))
    result = json.loads((folder / "summary.json").read_text())
    records = result["observations"]
    phases = result.get("phase_ticks", [])
    if not phases:
        trace = folder / f"seed-{result['seed']}-trace.json"
        if trace.is_file():
            rows = json.loads(trace.read_text())
            phases = [
                {"tick": next(group)[0], "phase": stage}
                for stage, group in groupby(rows, key=lambda row: row[2])
            ]
    phases = iter(phases)
    next_phase = next(phases, None)
    phase = "carry"
    if not records:
        raise ValueError("No recorded safety decisions")
    replay = SafetyReplay(folder, assets_path())
    video = cv2.VideoCapture(str(source))
    if not video.isOpened():
        raise ValueError("Isaac video was not finalized")
    canvas = np.empty((740, 1600, 3), dtype="u1")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        raw = Path(temp) / "overlay.mp4"
        writer = cv2.VideoWriter(
            str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1600, 740)
        )
        if not writer.isOpened():
            raise ValueError("Unable to write the Isaac overlay")
        j, i = -1, 0
        sample, panel = None, replay.draw(None, None, None)
        while True:
            ok, frame = video.read()
            if not ok:
                break
            tick = 1 + i * 8
            i += 1
            while j + 1 < len(records) and records[j + 1]["tick"] <= tick:
                j += 1
                item = records[j]
                with np.load(folder / f"sample-{item['seq']:03d}.npz") as data:
                    panel = replay.draw(item, data["q"], data["path"])
                    sample = item, cv2.resize(data["rgb"][:, :, ::-1], (400, 225))
            while next_phase and next_phase["tick"] <= tick:
                phase = next_phase["phase"]
                next_phase = next(phases, None)
            frame_overlay(frame, canvas, sample, panel, result, tick, phase)
            writer.write(canvas)
        if i:
            cv2.rectangle(canvas, (0, 514), (799, 739), (31, 27, 23), -1)
            passed = result["physics_passed"] and result["placement_completed"]
            status = (
                "PHYSX PLACEMENT PASSED" if passed else "PHYSX PLACEMENT INCOMPLETE"
            )
            caption(
                canvas,
                status,
                (19, 578),
                0.92,
                (112, 227, 132) if passed else (91, 194, 255),
            )
            if passed:
                caption(
                    canvas,
                    "Facing, row, tilt, deck/backing support and settling verified",
                    (19, 621),
                    0.65,
                )
            contacts = len(result["human_contact_pairs"])
            caption(
                canvas,
                f"Hand proxy collision pairs: {contacts}  |  seed {result['seed']}",
                (19, 666),
                0.62,
            )
            for _ in range(36):
                writer.write(canvas)
        writer.release()
        video.release()
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(raw),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-movflags",
                "+faststart",
                "-metadata",
                "comment=Hand mesh: Marin Saric, LibHand 0.9 (2011), CC BY 3.0.",
                str(output),
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    render(args.folder, args.output)
