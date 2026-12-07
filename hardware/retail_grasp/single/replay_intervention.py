"""Full dual RGB playback with retrospective, fixed-side TCP projection. No robot I/O."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from hand_flow import HandFlow
from hand_tracks import components

# Independently clicked approximate fingertip midpoints on the fixed left RGB.
# x values are local to the rightmost 400 pixels. Every fourth point is held out.
PIXELS = {
    0: [305, 294],
    400: [247, 188],
    425: [215, 218],
    450: [259, 267],
    470: [269, 239],
    495: [115, 169],
    525: [80, 176],
    551: [141, 202],
    580: [285, 222],
    620: [278, 214],
    690: [277, 254],
    715: [239, 177],
    741: [88, 170],
    772: [146, 195],
    800: [320, 209],
    840: [257, 264],
    866: [301, 222],
    894: [137, 167],
    931: [147, 201],
    954: [285, 258],
}


def project(rows, k):
    xyz = np.array(
        [r["links_in_base"]["openarm_right_fingertip_center"][:3] for r in rows]
    )
    uv = np.array(list(PIXELS.values()), float) + [240, 0]
    train = np.arange(len(uv)) % 4 != 3
    ok, r, t = cv2.solvePnP(xyz[list(PIXELS)][train], uv[train], k, None)
    if not ok:
        raise ValueError("Side projection fit failed")
    path = cv2.projectPoints(xyz, r, t, k, None)[0][:, 0]
    errors = np.linalg.norm(path[list(PIXELS)] - uv, axis=1)[~train]
    if not np.isfinite(path).all() or errors.max() > 30:
        raise ValueError("Side projection holdout failed")
    return path, errors


def observe(root, rows, out):
    import mediapipe as mp
    from hand_watch import HandPipeline, detect, segment

    (out / "sam").mkdir(exist_ok=True)
    with (
        mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5
        ) as detector,
        HandPipeline() as pipeline,
        (out / "hits.jsonl").open("w") as log,
    ):
        for i, row in enumerate(rows):
            views = []
            for name, cam in zip(("chest", "wrist"), ("chest", "left")):
                data = (root / row["views"][cam]["rgb"]).read_bytes()
                views.append(
                    dict(
                        camera_id=name,
                        stamp_ns=row["stamps"][cam + "_rgb_ns"],
                        jpeg=data,
                        rgb_sha256=hashlib.sha256(data).hexdigest(),
                    )
                )
            hits = {}
            detect(detector, views, hits)
            print(json.dumps([i, hits]), file=log)
            if i % 15 == 0:
                result = {}
                segment(pipeline, views, result)
                np.savez_compressed(
                    out / "sam" / f"{i}.npz", hand=result["hand"], pouch=result["pouch"]
                )


def overlap(boxes, path, radius):
    for x, y, x2, y2 in boxes:
        dist = np.linalg.norm(path - np.clip(path, [x, y], [x2, y2]), axis=1)
        if np.min(dist) <= radius:
            return True
    return False


def render(root, out, rows, path, errors, lag):
    hits = dict(
        json.loads(line)
        for f in sorted(out.glob("hits*.jsonl"))
        for line in f.read_text().splitlines()
    )
    if set(hits) != set(range(len(rows))):
        raise ValueError("Incomplete detector replay")
    track = [HandFlow(), HandFlow()]
    duration = (
        rows[-1]["stamps"]["chest_rgb_ns"] - rows[0]["stamps"]["chest_rgb_ns"]
    ) * 1e-9
    radius = round(max(errors)) + 22
    events = []
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1280x424",
        "-r",
        str((len(rows) - 1) / duration),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "19",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out / f"replay-{lag}.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
        for i, row in enumerate(rows):
            photos = []
            boxes = []
            sample = i - lag
            masks = None
            if sample >= 0 and sample % 15 == 0:
                with np.load(out / "sam" / f"{sample}.npz") as data:
                    masks = data["hand"]
            for j, cam in enumerate(("chest", "left")):
                image = cv2.imread(str(root / row["views"][cam]["rgb"]))
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                fast = np.zeros_like(gray)
                for pts in hits[i].get(str(j), []):
                    cv2.fillConvexPoly(fast, cv2.convexHull(np.int32(pts)), 1)
                key = cam + "_rgb_ns"
                seed = (
                    None if masks is None else (rows[sample]["stamps"][key], masks[j])
                )
                hands = track[j].update(row["stamps"][key], image, fast, seed)
                boxes.append(components(hands))
                photos.append(image)
            segment = path[i : i + 9]
            hit = overlap(boxes[1], segment, radius)
            state = "HOLD" if hit else ("OUTSIDE" if boxes[1] else "NO SIDE TRACK")
            events.append(dict(frame=i, hand=boxes, route_hit=hit))
            canvas = np.zeros((424, 1280, 3), "u1")
            canvas[:] = [38, 30, 24]
            color = (48, 70, 255) if hit else (130, 235, 136)
            side = photos[1]
            for x, y in np.int32(segment):
                cv2.circle(side, (x, y), radius, (0, 195, 255), 1, cv2.LINE_AA)
            cv2.polylines(side, [np.int32(segment)], False, (255, 255, 0), 3)
            for j, im in enumerate(photos):
                for x, y, x2, y2 in boxes[j]:
                    cv2.rectangle(im, (x, y), (x2, y2), (0, 0, 255), 3)
                canvas[32:392, j * 640 : (j + 1) * 640] = im
            for text, x, y, c in [
                (
                    f"CHEST RGB    frame {i:04d}     {i * duration / (len(rows) - 1):05.1f} s",
                    10,
                    23,
                    (255, 255, 255),
                ),
                ("FIXED LEFT RGB    " + state, 652, 23, color),
                (
                    "OFFLINE    Red: hand    Cyan: recorded TCP    Yellow: projected corridor    No motor commands",
                    10,
                    414,
                    (225, 225, 225),
                ),
            ]:
                cv2.putText(
                    canvas,
                    text,
                    (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.59,
                    c,
                    1,
                    cv2.LINE_AA,
                )
            video.stdin.write(canvas.tobytes())
            if i in (340, 406, 813, 1005):
                cv2.imwrite(str(out / f"demo-{lag}-{i}.jpg"), canvas)
        video.stdin.close()
        if video.wait() != 0:
            raise RuntimeError("Video encoding failed")
    (out / f"events-{lag}.json").write_text(json.dumps(events))
    print(
        len(events),
        duration,
        errors,
        "hold",
        sum(e["route_hit"] for e in events),
        "tracked",
        sum(bool(e["hand"][1]) for e in events),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--lag", type=int, choices=range(31), default=0)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.root.name != "20261201-201708-tubt5d21":
        parser.error("Side camera landmarks are specific to the Dec 1 recording")
    rows = [
        json.loads(s) for s in (args.root / "frames.jsonl").read_text().splitlines()
    ]
    intrinsics = json.loads((args.root / "camera.json").read_text())["left"]
    path, errors = project(rows, np.array(intrinsics["k"]).reshape(3, 3))
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.reuse:
        observe(args.root, rows, args.output)
    render(args.root, args.output, rows, path, errors, args.lag)
