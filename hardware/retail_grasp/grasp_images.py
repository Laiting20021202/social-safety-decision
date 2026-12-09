"""Display-only SAM3 masks on their original RGB exposures, independent of the driver."""

import hashlib
import threading
import time

import cv2
import numpy as np

from active.vision import CHEST, WRIST, MAX_AGE_NS
from sim3d.semantic import POUCH_PROMPT, PROMPT, SemanticPair


def outline(image, mask, label, color):
    if mask is None:
        return
    contours, _ = cv2.findContours(mask.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < 35:
            continue
        cv2.drawContours(image, [contour], 0, color, 2, cv2.LINE_AA)
        x, y, _, _ = cv2.boundingRect(contour)
        cv2.putText(image, label, (min(x + 2, image.shape[1] - 80), max(52, y - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, .54, color, 2, cv2.LINE_AA)


class CameraLabels:
    """Keep each mask tied to its image. A slow worker cannot block hand monitoring."""

    def __init__(self, images):
        self.images = images
        self.latest = {}
        self.status = "STARTING SAM3"
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        from grasp_cloud import pouch_image

        last = {CHEST: 0, WRIST: 0}
        while not self.stop.is_set():
            try:
                with SemanticPair() as model:
                    while not self.stop.wait(.02):
                        with self.images.lock:
                            frames = self.images.frames.copy()
                        now = time.time_ns()
                        views, source = [], {}
                        for name, (stamp, frame) in frames.items():
                            if stamp <= last[name] or not 0 <= now - stamp <= MAX_AGE_NS:
                                continue
                            last[name] = stamp
                            ok, jpeg = cv2.imencode(".jpg", frame)
                            if not ok:
                                raise ValueError("invalid camera frame")
                            data = jpeg.tobytes()
                            views.append(dict(camera_id=name, stamp_ns=stamp, jpeg=data,
                                              rgb_sha256=hashlib.sha256(data).hexdigest()))
                            source[name] = frame
                        if not views:
                            continue
                        result = model.infer(views, profile="handoff")
                        updated = {}
                        for view in result["views"]:
                            if view["processed"]:
                                masks = view["concept_masks"]
                                name = view["camera_id"]
                                packet = next(v for v in views if v["camera_id"] == name)
                                _, artwork = pouch_image(packet["jpeg"])
                                pouch = masks[POUCH_PROMPT].astype("u1")
                                count, components = cv2.connectedComponents(pouch)
                                cod = artwork.copy()
                                if artwork.any():
                                    for index in range(1, count):
                                        part = components == index
                                        if (part & (artwork != 0)).sum() > .5 * artwork.sum():
                                            cod = part.astype("u1")
                                            break
                                updated[name] = (view["stamp_ns"], source[name], pouch & (cod == 0),
                                                 cod, masks[PROMPT])
                        self.latest = {**self.latest, **updated}
                        self.status = "SAM3" if len(updated) == len(views) else "SAM3 UNAVAILABLE"
            except (RuntimeError, ValueError, OSError) as exc:
                self.status = "SAM3 OFFLINE"
                print(self.status, exc, flush=True)
                self.stop.wait(3)

    def draw(self, name, stamp, frame, shapes=()):
        from hand_flow import advance

        image = frame.copy()
        human = np.zeros(frame.shape[:2], "u1")
        scale = np.asarray(frame.shape[1::-1]) / [320, 180]
        for shape in shapes:
            points = np.rint(np.asarray(shape[:21])*scale).astype("i4")
            cv2.fillConvexPoly(human, cv2.convexHull(points), 1)
        sample = self.latest.get(name)
        if sample is not None and sample[1].shape == frame.shape and 0 <= stamp - sample[0] <= 2_500_000_000:
            before = cv2.cvtColor(sample[1], cv2.COLOR_BGR2GRAY)
            after = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for mask, title in zip(sample[2:], ("Snack pouch", "Cod pouch", "Hand")):
                if mask.any():
                    visible = mask if stamp == sample[0] else advance(before, after, mask.astype("u1"))
                    if title == "Hand":
                        human |= visible.astype("u1")
                    else:
                        outline(image, visible, title, (255, 85, 30))
        outline(image, human, "Hand", (40, 65, 245))
        return image

    def close(self):
        self.stop.set()
        self.thread.join()
