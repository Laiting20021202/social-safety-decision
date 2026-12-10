"""Current RGB artwork checks for the hand detector and display-only SAM3 overlays."""

import hashlib
import threading
import time

import cv2
import numpy as np

from active.vision import CHEST, WRIST, MAX_AGE_NS
from sim3d.semantic import POUCH_PROMPT, PROMPT, SemanticPair


class PrintedSurface:
    """Verify that the whole landmark footprint still shows the known, uncovered film artwork."""

    def __init__(self, photo, workcell=None):
        self.sift = cv2.SIFT_create(nfeatures=900, contrastThreshold=.014)
        source = cv2.imread(str(photo))
        self.templates = []
        if source is not None:
            h, w = source.shape[:2]
            film = source[round(.039*h):round(.962*h), round(.198*w):round(.808*w)]
            scaled = cv2.resize(film, (300, round(300*film.shape[0]/film.shape[1])),
                                interpolation=cv2.INTER_AREA)
            self.add_film(scaled)
        if workcell is not None:
            film = cv2.imread(str(workcell))
            if film is not None:
                self.add_film(film)

    def add_film(self, film):
        # Use the logo and fish artwork on the two reference photos. The clear window
        # between them can show an unrelated background or a hand behind the packet.
        h = len(film)
        for image in (film[:round(.33*h)], film[round(.57*h):]):
            kp, desc = self.sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
            if desc is not None and len(desc) >= 12:
                self.templates.append((image, np.float32([k.pt for k in kp]), desc))

    def covers(self, image, shape):
        if not self.templates:
            return False
        h, w = image.shape[:2]
        points = np.asarray(shape[:21]) * [w/320., h/180.]
        if points.shape != (21, 2) or not np.isfinite(points).all():
            return False
        if np.any(points < 3) or np.any(points > [w-4, h-4]):
            return False
        x, y, width, height = cv2.boundingRect(points.astype("f4"))
        margin = max(55, width, height)
        x0, y0 = max(0, x-margin), max(0, y-margin)
        roi = image[y0:y+height+margin, x0:x+width+margin]
        kp, desc = self.sift.detectAndCompute(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), None)
        if desc is None or len(desc) < 12:
            return False
        footprint = cv2.convexHull(np.rint(points - [x0, y0]).astype("i4"))
        return any(self.matches(roi, kp, desc, footprint, template) for template in self.templates)

    @staticmethod
    def matches(roi, kp, desc, footprint, template):
        film, points, descriptors = template
        good = {}
        for m, n in cv2.BFMatcher().knnMatch(desc, descriptors, k=2):
            if m.distance < .72*n.distance and (m.trainIdx not in good or m.distance < good[m.trainIdx].distance):
                good[m.trainIdx] = m
        if len(good) < 12:
            return False
        src = points[list(good)]
        dst = np.float32([kp[m.queryIdx].pt for m in good.values()])
        hom, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 1.8)
        if hom is None or inliers is None or inliers.sum() < 12 or not np.isfinite(hom).all():
            return False
        support = cv2.convexHull(dst[inliers.ravel() != 0])
        if any(cv2.pointPolygonTest(support, tuple(map(float, pt[0])), True) < 2 for pt in footprint):
            return False
        crop = cv2.warpPerspective(film, hom, roi.shape[1::-1])
        mask = np.zeros(roi.shape[:2], "u1")
        cv2.fillConvexPoly(mask, footprint, 1)
        mask = cv2.dilate(mask, np.ones((5, 5), "u1")).astype(bool)
        a, b = (cv2.GaussianBlur(img, (3, 3), 0).astype("f4") for img in (crop, roi))
        if mask.sum() < 40 or np.std(a[mask], axis=0).max() < 18:
            return False
        bias = np.clip(np.median(b[mask] - a[mask], axis=0), -18, 18)
        residual = np.max(abs(a + bias - b), axis=2)
        # A partly covered print or a nearby matching logo cannot clear a hand.
        return bool(residual[mask].max() < 38 and cv2.blur(residual, (5, 5))[mask].max() < 21
                    and np.corrcoef(a[mask].ravel(), b[mask].ravel())[0, 1] > .94)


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

    def draw(self, name, stamp, frame, shapes=(), *, fresh_hands=True):
        from hand_flow import advance

        image = frame.copy()
        human = np.zeros(frame.shape[:2], "u1")
        scale = np.asarray(frame.shape[1::-1]) / [320, 180]
        for shape in shapes if fresh_hands else ():
            points = np.rint(np.asarray(shape[:21])*scale).astype("i4")
            cv2.fillConvexPoly(human, cv2.convexHull(points), 1)
        sample = self.latest.get(name)
        if sample is not None and sample[1].shape == frame.shape and 0 <= stamp - sample[0] <= 2_500_000_000:
            before = cv2.cvtColor(sample[1], cv2.COLOR_BGR2GRAY)
            after = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for mask, title in zip(sample[2:], ("Snack pouch", "Cod pouch", "Hand")):
                if not mask.any():
                    continue
                if title == "Hand":
                    if fresh_hands and stamp == sample[0]:
                        human |= mask.astype("u1")
                else:
                    visible = mask if stamp == sample[0] else advance(before, after, mask.astype("u1"))
                    outline(image, visible, title, (255, 85, 30))
        outline(image, human, "Hand", (40, 65, 245))
        return image

    def close(self):
        self.stop.set()
        self.thread.join()
