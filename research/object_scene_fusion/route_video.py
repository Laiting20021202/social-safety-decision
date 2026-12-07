"""Review the entire Isaac film with logged RGB masks and base-frame XY samples."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from route_audit import JOINTS, LEFT_FINGER, TIP_LINK, Model

RED, BLUE, GREEN = (83, 78, 255), (255, 143, 55), (132, 226, 95)
LIGHT, MUTED = (244, 242, 234), (193, 185, 167)
DARK = (32, 26, 20)


def label(im, text, x, y, color=LIGHT, size=0.50):
    cv2.putText(im, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def xy(points):
    return np.rint(np.asarray(points)[..., :2] * [360, -360] + [995, 109]).astype("i4")


def panel(folder, row, model):
    out = np.full((300, 1200, 3), DARK, np.uint8)
    stem = folder / f"sample-{int(row['seq']):03d}"
    result = json.loads(stem.with_suffix(".json").read_text())
    paired = stem.with_name(stem.name + "-rgbd.npz")
    if not paired.is_file():
        label(out, "Geometry unavailable", 15, 35)
        return out
    with np.load(stem.with_suffix(".npz")) as data, np.load(paired) as masks:
        for i, channel in enumerate(("rgb", "wrist_rgb")):
            rgb = cv2.cvtColor(data[channel], cv2.COLOR_RGB2BGR)
            for category, color in (("pouch", BLUE), ("hand", RED)):
                contours, _ = cv2.findContours(
                    masks[category][i].astype("u1"),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                cv2.drawContours(rgb, contours, -1, color, 3)
            out[37:262, i * 400 : (i + 1) * 400] = cv2.resize(rgb, (400, 225))
        label(out, "CHEST  /  decision input", 12, 25)
        label(out, "LEFT WRIST  /  decision input", 411, 25)
        label(out, "Hand", 12, 288, RED)
        label(out, "Pouch estimate", 81, 288, BLUE)
        label(out, "Remaining TCP path", 258, 288, GREEN)
        label(out, "Base XY  /  100 mm grid", 817, 25)
        for x in range(815, 1200, 36):
            cv2.line(out, (x, 37), (x, 262), (61, 52, 44))
        for y in range(37, 263, 36):
            cv2.line(out, (815, y), (1199, y), (61, 52, 44))
        points = masks["pointmap_base"].reshape(-1, 3)
        ids = masks["labels"].ravel()
        for idx, color in enumerate(((148, 135, 112), RED, BLUE)):
            px = xy(points[(ids == idx) & np.isfinite(points).all(axis=1)])
            x, y = px.T
            valid = (x >= 815) & (x < 1200) & (y >= 37) & (y <= 262)
            out[y[valid], x[valid]] = color
        q, path = data["q"], data["path"]
        tcp = []
        for pose in path:
            joints = np.r_[q[:7], pose, q[15]]
            fk = model.frames(dict(zip((*JOINTS, LEFT_FINGER), joints)))
            tcp.append(
                np.linalg.solve(fk["openarm_body_link0"], fk[TIP_LINK])[:3, 3]
            )
        cv2.polylines(out, [xy(tcp)], False, GREEN, 2, cv2.LINE_AA)
        cv2.circle(out, tuple(xy(tcp[0])), 4, GREEN, -1)
        label(out, "+X right   +Y up   /   RGB point estimates", 817, 288, MUTED, 0.46)
        reason = (
            "Unresolved range in path"
            if result.get("unknown_in_route")
            else "Predicted intersection"
            if result.get("conflict_s") is not None
            else "Clearance pending"
            if row["action"] == "hold"
            else "No conflict flagged"
        )
        label(out, reason, 510, 288, LIGHT)
    return out


def render(folder, audit, target):
    summary = json.loads((folder / "summary.json").read_text())
    model = Model((folder / "model/native.urdf").read_text())
    with audit.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(summary["observations"]) or not rows:
        raise ValueError("Decision count mismatch")
    cap = cv2.VideoCapture(str(next(folder.glob("seed-*-raw.mp4"))))
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 15:
        raise ValueError("Expected the original 15 fps film")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        "1200x880",
        "-framerate",
        "15",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-metadata",
        "comment=Isaac Sim 4.5. LibHand 0.9, Marin Saric (2011), CC BY 3.0. Annotated replay.",
        str(target),
    ]
    timeline = summary["phase_ticks"]
    trace = list(folder.glob("seed-*-trace.json"))
    if trace:
        timeline = []
        for tick, _, phase, *_ in json.loads(trace[0].read_text()):
            if not timeline or phase != timeline[-1]["phase"]:
                timeline.append({"phase": phase, "tick": tick})
    index = -1
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        canvas = np.full((880, 1200, 3), DARK, np.uint8)
        label(
            canvas,
            "No decision exposure yet. The upper panels show the original simulation.",
            20,
            650,
        )
        for i in range(n):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Frame {i} unreadable")
            tick = 8 * i + 1
            canvas[:512] = frame
            canvas[:35, :800] = DARK
            canvas[:28, 800:] = DARK
            canvas[512:580] = DARK
            title = f"ISAAC 4.5   /   ONE POUCH   /   {summary['hand_scenario'].upper()}   /   83911"
            label(canvas, title, 12, 24, LIGHT, 0.54)
            label(canvas, "SIMULATION TIME", 610, 24, MUTED)
            label(canvas, "Left wrist camera", 810, 20)
            while index + 1 < len(rows) and int(rows[index + 1]["tick"]) <= tick:
                index += 1
                canvas[580:] = panel(folder, rows[index], model)
            phases = [p["phase"] for p in timeline if p["tick"] <= tick]
            phase = phases[-1] if phases else "initialization / left view search"
            label(
                canvas,
                f"{phase.upper()}    |    {tick / 120:.2f} s simulation time",
                12,
                539,
            )
            label(
                canvas,
                "Physics pauses during inference   /   simulated mount",
                680,
                539,
                MUTED,
            )
            if index >= 0:
                r = rows[index]
                delta = (tick - int(r["tick"])) / 120
                label(
                    canvas,
                    f"Last #{r['seq']}  ({delta:.2f} s ago)   {r['action'].upper()}",
                    12,
                    568,
                    GREEN if r["action"] == "proceed" else RED,
                )
                label(
                    canvas,
                    f"450 ms check   {r['live'].upper()}  ({float(r['age_ms']):.0f} ms)",
                    389,
                    568,
                )
                label(canvas, f"Guard replay   {r['guard_geometry'].upper()}", 818, 568)
            proc.stdin.write(canvas.tobytes())
    cap.release()
    if proc.returncode or index + 1 != len(rows):
        raise ValueError("Incomplete encode or decision timeline")
    print(target, n, "frames", len(rows), "observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "audit", "target"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    render(args.folder, args.audit, args.target)
