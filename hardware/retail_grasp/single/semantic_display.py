"""Display-only packets for the active RViz graph. Never feed the motion guard."""

import time
from pathlib import Path

import cv2
import numpy as np
from hand_flow import HandFlow
from rgb_matches import transform

HAND = (0, 0, 255)
POUCH = (255, 0, 0)
TTL = 2.5


def annotate(view, hand, pouch, landmarks=()):
    frame = cv2.imdecode(np.frombuffer(view["jpeg"], "u1"), 1)
    h, w = frame.shape[:2]
    masks = np.zeros((2, h, w), "u1")
    for i, (mask, color) in enumerate(((pouch, POUCH), (hand, HAND))):
        if mask is not None:
            masks[i] = mask
        if i == 1:
            for points in landmarks:
                cv2.fillConvexPoly(masks[i], cv2.convexHull(np.int32(points)), 1)
        parts, _ = cv2.findContours(
            masks[i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for part in parts:
            x, y, bw, bh = cv2.boundingRect(part)
            if bw * bh >= 16:
                cv2.rectangle(frame, (x, y), (x + bw - 1, y + bh - 1), color, 3)
    return frame, masks


def same_print(views, masks):
    """Confirm one shared pouch by print correspondences, never by local IDs."""
    if len(views) != 2 or masks is None or any(np.count_nonzero(m) < 400 for m in masks):
        return False
    orb = cv2.ORB_create(nfeatures=900, edgeThreshold=8)
    features = []
    for view, mask in zip(views, masks):
        gray = cv2.imdecode(np.frombuffer(view["jpeg"], "u1"), 0)
        points, desc = orb.detectAndCompute(gray, mask.astype("u1") * 255)
        if desc is None or len(points) < 12:
            return False
        features.append((points, desc))
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(features[0][1], features[1][1], k=2)
    matches = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    if len({m.trainIdx for m in matches}) < 12:
        return False
    a = np.float32([features[0][0][m.queryIdx].pt for m in matches])
    b = np.float32([features[1][0][m.trainIdx].pt for m in matches])
    _, inliers = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    if inliers is None or inliers.sum() < max(12, 0.5 * len(matches)):
        return False
    keep = inliers.ravel() > 0
    return all(np.ptp(p[keep], axis=0).min() >= 24 for p in (a, b))


def save(
    folder,
    views,
    hand=None,
    pouch=None,
    fast=None,
    tracks=None,
    live=False,
    event=False,
    preview=False,
):
    if folder is None:
        return
    try:
        frames = []
        rectangles = []
        shared = (
            live and tracks is not None
            and len(tracks[0][0]) == len(tracks[1][0]) == 1
            and same_print(views, pouch)
        )
        for i, v in enumerate(views):
            frame, masks = annotate(
                v,
                None if hand is None else hand[i],
                None if pouch is None else pouch[i],
                (fast or {}).get(i, ()),
            )
            if tracks is not None:
                for j, group in enumerate(tracks[i]):
                    stats = cv2.connectedComponentsWithStats(masks[j])[2][1:]
                    for track, box in zip(group, stats):
                        identity = track["id"]
                        prefix = "P" if j == 0 else "H"
                        if i == 1 and j == 0:
                            if shared:
                                identity = tracks[0][0][0]["id"]
                            else:
                                prefix = "W-P"
                        if box[4] >= 60:
                            rectangles.append([i, j, identity, *box[:4]])
                        x, y = np.rint(track["center"]).astype(int)
                        text = prefix + str(identity)
                        cv2.putText(
                            frame,
                            text,
                            (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 0, 0),
                            4,
                        )
                        cv2.putText(
                            frame,
                            text,
                            (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (255, 255, 255),
                            1,
                        )
            frames.append(frame)
            if i == 0:
                chest_masks = masks
        name = (
            "tracked.npz"
            if live
            else ("fast-hand.npz" if fast else "semantic-pair.npz")
        )
        if event:
            name = "hand-event.npz"
        tmp = folder / (name + ".tmp")
        with tmp.open("wb") as file:
            np.savez(
                file,
                frames=np.stack(frames),
                preview=preview,
                shared_pouch=shared,
                masks=chest_masks,
                rectangles=np.array(rectangles, dtype="i4").reshape(-1, 7),
                jpeg=np.frombuffer(views[0]["jpeg"], "u1"),
                ids=np.asarray(
                    [
                        [cls, t["id"], *t["center"]]
                        for cls, group in enumerate(tracks[0] if tracks else [])
                        for t in group
                    ],
                    float,
                ).reshape(-1, 4),
                K=views[0]["K"],
                stamps=[v["stamp_ns"] for v in views],
                arrival=views[0]["arrival"],
            )
        tmp.replace(folder / name)
    except (OSError, ValueError, cv2.error, KeyError) as exc:
        print("RViz annotation unavailable", exc, flush=True)


class Display:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.key = self.data = None

    def latest(self):
        for name in ("tracked.npz", "fast-hand.npz", "semantic-pair.npz"):
            path = self.folder / name
            try:
                key = (path, path.stat().st_mtime_ns)
                if self.key != key:
                    with np.load(path, allow_pickle=False) as item:
                        self.data = dict(item)
                    self.key = key
                age = time.monotonic() - float(self.data["arrival"])
                if 0 <= age <= (0.48 if name == "tracked.npz" else TTL):
                    return self.data, age
                if name == "tracked.npz":
                    return None, None
            except (OSError, ValueError, KeyError):
                continue
        return None, None


class VisualTracks:
    """Revalidate each detection on current pixels. Display only, no clearance."""

    def __init__(self):
        self.templates = {}
        self.last_sam = None
        self.matcher = None
        self.flow = [HandFlow(), HandFlow()]
        self.references = [None, None]
        self.accepted = [0, 0]
        self.last_match = [0, 0]

    def seed(self, i, cls, view, mask, stamp):
        gray = cv2.imdecode(np.frombuffer(view["jpeg"], "u1"), 0)
        boxes = cv2.connectedComponentsWithStats(mask.astype("u1"))[2][1:]
        templates = []
        for x, y, w, h, area in boxes:
            if area < 90 or min(w, h) < 8:
                continue
            crop = gray[y : y + h, x : x + w]
            if crop.std() > 7:
                templates.append(
                    (x, y, crop.copy(), mask[y : y + h, x : x + w].astype("u1").copy())
                )
        old = self.templates.get((i, cls))
        if templates and (not old or stamp >= old[0]):
            # SAM edges and the printed-face polygon have different extents.
            # Preserve the outline only when the new exposure independently
            # confirms both the texture and the same single instance.
            if (
                cls == 0
                and old
                and len(templates) == len(old[1]) == 1
                and 0 < stamp - old[0] <= 5_000_000_000
            ):
                aligned = np.zeros_like(gray)
                if self.verify(gray, old[1][0], aligned, 0.93):
                    union = np.count_nonzero(aligned | mask)
                    if np.count_nonzero(aligned & mask) >= 0.60 * union:
                        x, y, w, h = cv2.boundingRect(aligned)
                        templates = [
                            (
                                x,
                                y,
                                gray[y : y + h, x : x + w].copy(),
                                aligned[y : y + h, x : x + w].copy(),
                            )
                        ]
            self.templates[i, cls] = (stamp, templates)
            if cls == 0:
                self.references[i] = view["jpeg"]

    def proposal(self, i, view, stamp, shape, x, y, crop):
        if self.matcher is None:
            return None
        now = view["stamp_ns"]
        if now > stamp:
            self.matcher.pending[i] = (stamp, now, self.references[i], view["jpeg"])
        pair = self.matcher.matches[i]
        if pair is None or pair[0] != stamp or not 0 <= now - pair[1] <= 900_000_000:
            return None
        gray = cv2.imdecode(np.frombuffer(view["jpeg"], "u1"), 0)
        full = np.zeros_like(gray)
        h, w = shape.shape
        full[y : y + h, x : x + w] = shape
        matrix = transform(full, pair[2])
        if matrix is None:
            return None
        matrix[:, 2] += matrix[:, :2] @ [x, y]
        corners = (
            np.float32([[0, 0], [w, 0], [0, h], [w, h]]) @ matrix[:, :2].T
            + matrix[:, 2]
        )
        left, top = np.floor(corners.min(0)).astype(int)
        width, height = np.ceil(corners.max(0)).astype(int) - [left, top]
        if not (0 < width <= gray.shape[1] and 0 < height <= gray.shape[0]):
            return None
        matrix[:, 2] -= [left, top]
        return pair[1], (
            left,
            top,
            cv2.warpAffine(
                crop, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE
            ),
            cv2.warpAffine(shape, matrix, (width, height), flags=cv2.INTER_NEAREST),
        )

    @staticmethod
    def verify(gray, template, mask, threshold):
        x, y, crop, shape = template
        h, w = shape.shape
        left, top = max(0, x - 70), max(0, y - 70)
        search = gray[top : y + h + 70, left : x + w + 70]
        if search.shape[0] < h or search.shape[1] < w:
            return False
        score = cv2.matchTemplate(search, crop, cv2.TM_CCOEFF_NORMED)
        _, best, _, (dx, dy) = cv2.minMaxLoc(score)
        if best < threshold:
            return False
        mask[top + dy : top + dy + h, left + dx : left + dx + w] |= shape
        return True

    def update(self, views, fast, sam):
        if sam and self.last_sam != sam[0][0]["stamp_ns"]:
            originals, result = sam
            self.last_sam = originals[0]["stamp_ns"]
            for i, view in enumerate(originals):
                if result.get("pouch") is not None:
                    self.seed(i, 0, view, result["pouch"][i], view["stamp_ns"])
        groups = [[], []]
        for i, v in enumerate(views):
            image = cv2.imdecode(np.frombuffer(v["jpeg"], "u1"), 1)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            hand = np.zeros_like(gray)
            for points in fast.get(i, ()):
                cv2.fillConvexPoly(hand, cv2.convexHull(np.int32(points)), 1)
            evidence = None
            if sam and sam[1].get("hand") is not None:
                evidence = (sam[0][i]["stamp_ns"], sam[1]["hand"][i])
            groups[1].append(self.flow[i].update(v["stamp_ns"], image, hand, evidence))
            mask = np.zeros_like(gray)
            stamp, templates = self.templates.get((i, 0), (0, []))
            if 0 <= v["stamp_ns"] - stamp <= 5_000_000_000:
                for template in templates:
                    x, y, crop, shape = template
                    proposal = self.proposal(i, v, stamp, shape, x, y, crop)
                    if proposal is not None and self.verify(
                        gray, proposal[1], mask, 0.78
                    ):
                        if proposal[0] != self.last_match[i]:
                            self.last_match[i] = proposal[0]
                            self.accepted[i] += 1
                        continue
                    self.verify(gray, template, mask, 0.78)
            groups[0].append(mask)
        return groups
