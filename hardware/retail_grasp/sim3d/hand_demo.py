"""Overlay recorded simulator decisions on the original Isaac video."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def render(folder, output):
    # Isaac writes a frame every eight 120 Hz physics ticks.
    source = next(folder.glob("seed-*-raw.mp4"))
    records = [
        json.loads(f.read_text()) for f in sorted(folder.glob("sample-???.json"))
    ]
    start_tick = 1  # The study writes after incrementing the first physics step.
    stops = [r for r in records if r.get("hand_boxes") or r.get("boxes")]
    if not stops:
        raise ValueError("No recorded obstacle interval")
    video = cv2.VideoCapture(str(source))
    if not video.isOpened():
        raise ValueError("Isaac video was not finalized")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        raw = Path(temp) / "overlay.mp4"
        writer = cv2.VideoWriter(
            str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1200, 600)
        )
        if not writer.isOpened():
            raise ValueError("Unable to write the Isaac overlay")
        i, j = 0, -1
        sampled = None
        while True:
            ok, frame = video.read()
            if not ok:
                break
            tick = start_tick + i * 8
            i += 1
            while j + 1 < len(records) and records[j + 1]["tick"] <= tick:
                j += 1
                with np.load(
                    folder / f"sample-{records[j]['seq']:03d}.npz"
                ) as rgb_sample:
                    sampled = cv2.resize(rgb_sample["rgb"][:, :, ::-1], (400, 225))
            canvas = np.full((600, 1200, 3), (27, 23, 18), dtype="u1")
            canvas[:512] = frame
            # Replace the archived three-bag study's stage title.
            cv2.rectangle(canvas, (0, 0), (800, 36), (39, 31, 24), -1)
            cv2.putText(
                canvas,
                "OpenArm V10   |   Single-pouch human intrusion study",
                (15, 24),
                0,
                0.66,
                (241, 234, 224),
                1,
                cv2.LINE_AA,
            )
            recent = records[j] if j >= 0 and tick - records[j]["tick"] < 95 else None
            if recent is not None and stops[0]["tick"] - 22 <= tick:
                action = recent["action"].upper()
                color = (75, 168, 251) if action == "HOLD" else (172, 223, 96)
                if action == "HOLD":
                    summary = "Hand risk or incomplete 3D clearance"
                elif action == "REROUTE":
                    summary = "A revised path passed the scene check"
                else:
                    summary = "Remaining route passed MoveIt"
                cv2.putText(
                    canvas,
                    f"{action}    {summary}",
                    (19, 544),
                    0,
                    0.74,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                if sampled is not None:
                    canvas[284:509, 800:1200] = sampled
                    cv2.rectangle(canvas, (800, 254), (1200, 283), (29, 26, 22), -1)
                    cv2.putText(
                        canvas,
                        "Chest D415  |  Last checked RGB",
                        (810, 277),
                        0,
                        0.54,
                        (230, 230, 230),
                        1,
                        cv2.LINE_AA,
                    )
                for box in recent.get("hand_boxes", []):
                    x, y, X, Y = box
                    u = lambda p: int(800 + p * 400 / 640)
                    v = lambda p: int(284 + p * 225 / 360)
                    cv2.rectangle(
                        canvas, (u(x), v(y)), (u(X), v(Y)), color, 1, cv2.LINE_AA
                    )
                line = f"RGB sample {recent['seq']:02d}   |   {recent['inference_ms']:.0f} ms 3D inference   |   {recent['response_ms']:.0f} ms total processing"
            else:
                line = "Three scripted reaches. Finger poses, depth, and test timing are not passed to the planner."
            cv2.putText(
                canvas, line, (20, 574), 0, 0.55, (205, 201, 195), 1, cv2.LINE_AA
            )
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
                "comment=Hand model: Marin Šarić, LibHand 0.9 (2011), CC BY 3.0. Animated finger rig and cloth sleeve.",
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
