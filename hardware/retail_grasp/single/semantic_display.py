"""Display-only packets for the active RViz graph. Never feed the motion guard."""

import time
from pathlib import Path

import cv2
import numpy as np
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


def save(
    folder,
    views,
    hand=None,
    pouch=None,
    fast=None,
    tracks=None,
    live=False,
    event=False,
):
    if folder is None:
        return
    try:
        frames = []
        for i, v in enumerate(views):
            frame, masks = annotate(
                v,
                None if hand is None else hand[i],
                None if pouch is None else pouch[i],
                (fast or {}).get(i, ()),
            )
            if tracks is not None:
                for j, group in enumerate(tracks[i]):
                    for track in group:
                        x, y = np.rint(track["center"]).astype(int)
                        text = ("P" if j == 0 else "H") + str(track["id"])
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
                masks=chest_masks,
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
                for cls, name in enumerate(("pouch", "hand")):
                    if result.get(name) is not None:
                        self.seed(i, cls, view, result[name][i], view["stamp_ns"])
        groups = [[], []]
        for i, v in enumerate(views):
            gray = cv2.imdecode(np.frombuffer(v["jpeg"], "u1"), 0)
            for cls in range(2):
                mask = np.zeros_like(gray)
                if cls == 1 and fast.get(i):
                    for points in fast[i]:
                        cv2.fillConvexPoly(mask, cv2.convexHull(np.int32(points)), 1)
                    self.seed(i, cls, v, mask, v["stamp_ns"])
                else:
                    stamp, templates = self.templates.get((i, cls), (0, []))
                    age = (v["stamp_ns"] - stamp) * 1e-9
                    if 0 <= age <= (2.5 if cls else 5.0):
                        for template in templates:
                            if not cls:
                                x, y, crop, shape = template
                                proposal = self.proposal(i, v, stamp, shape, x, y, crop)
                                if proposal is not None and self.verify(
                                    gray, proposal[1], mask, 0.78
                                ):
                                    if proposal[0] != self.last_match[i]:
                                        self.last_match[i] = proposal[0]
                                        self.accepted[i] += 1
                                    continue
                            self.verify(gray, template, mask, 0.82 if cls else 0.78)
                groups[cls].append(mask)
        return groups
