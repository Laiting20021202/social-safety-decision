"""Render exposure-aligned SAM 3 tracks and Temporal points for RViz and replay."""

import cv2
import numpy as np

from hand_tracks import Tracks, components


class HandView:
    def __init__(self):
        self.tracks = [Tracks(), Tracks()]

    def update(self, sample, result, source):
        images = [sample["rgb"], sample["wrist_rgb"]]
        frames = [cv2.cvtColor(image, cv2.COLOR_RGB2BGR) for image in images]
        stamp = int(sample["camera_stamps_ns"][0])
        boxes = [[], []]
        points = np.empty((0, 3), dtype="f4")
        colors = np.empty((0, 3), dtype="u1")
        if not source.is_file():
            source = source.with_name(source.name.replace("-rgbd.npz", "-semantic.npz"))
        if not source.is_file():
            for i, group in enumerate(result.get("fast_boxes", [])):
                for rect in group:
                    x, y, x1, y1 = np.rint(rect).astype(int)
                    cv2.rectangle(frames[i], (x, y), (x1, y1), (50, 120, 255), 2)
                    cv2.putText(frames[i], "Landmarks", (x, max(20, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, .55, (50, 120, 255), 2)
                    boxes[i].append((None, rect))
        if source.is_file():
            with np.load(source) as data:
                if "image_uv" in data:
                    uv = np.rint(data["image_uv"]).astype(int)
                    valid = ((uv >= 0) & (uv < images[0].shape[1::-1])).all(-1)
                    points = data["pointmap_base"][valid]
                    view = np.nonzero(valid)[0]
                    u, v = uv[valid].T
                    colors = np.stack(images)[view, v, u]
                    colors[data["labels"][valid] == 1] = [255, 108, 54]
                for i, frame in enumerate(frames):
                    mask = data["hand"][i]
                    rects = [
                        r
                        for r in components(mask)
                        if (r[2] - r[0]) * (r[3] - r[1]) >= 160
                    ]
                    # Keep the association for short dropouts, never draw a missed box.
                    tracker = self.tracks[i]
                    if stamp - tracker.stamp > 350_000_000:
                        tracker.previous.clear()
                    tracks = tracker.update(stamp, rects) if rects else []
                    for rect, track in zip(rects, tracks, strict=True):
                        x, y, x1, y1 = rect
                        boxes[i].append((track["id"], rect))
                        cv2.rectangle(
                            frame, (x, y), (x1 - 1, y1 - 1), (50, 120, 255), 3
                        )
                        cv2.putText(
                            frame,
                            f"Hand {track['id']}",
                            (x, max(y - 7, 21)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (50, 120, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    contour, _ = cv2.findContours(
                        data["pouch"][i].astype("u1"),
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE,
                    )
                    cv2.drawContours(frame, contour, -1, (245, 199, 60), 2)
        for i, frame in enumerate(frames):
            title = "CHEST" if i == 0 else "LEFT WRIST"
            banner = f"{title}   #{result['seq']:03d}   {result['action'].upper()}   |   Native timing: {result['live_action'].upper()}"
            canvas = cv2.copyMakeBorder(
                frame, 36, 0, 0, 0, cv2.BORDER_CONSTANT, value=(39, 31, 24)
            )
            cv2.putText(
                canvas,
                banner,
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.59,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
            frames[i] = canvas
        return frames, points, colors, boxes


def visible_hand_boxes(source):
    """Display the observed surface only. Never use this estimate for collision checks."""
    if not source.is_file():
        return []
    with np.load(source) as data:
        if "pointmap_base" not in data:
            return []
        labels, xyz = data["labels"], data["pointmap_base"]
    boxes = []
    for mask, points in zip(labels == 1, xyz, strict=True):
        count, ids = cv2.connectedComponents(mask.astype("u1"))
        for i in range(1, count):
            p = points[ids == i]
            p = p[np.isfinite(p).all(1)]
            if len(p) < 24:
                continue
            lo, hi = np.quantile(p, [0.02, 0.98], axis=0)
            if np.max(hi - lo) > 0.30 or np.max(hi - lo) < 0.05:
                continue
            # Both cameras can see the same hand. Keep one box for overlapping surfaces.
            if any(np.all((a <= hi) & (lo <= b)) for a, b in boxes):
                continue
            boxes.append((lo, hi))
    return boxes
