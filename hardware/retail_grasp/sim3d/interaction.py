"""HOI-DETR records and a MediaPipe baseline for the Isaac hand experiment."""

import time

import numpy as np
from active.metric import bounds


def hoi_detr_frame(record, *, width, height, minimum=0.4):
    """Attach hand-object edges to detections from the same fresh RGB frame."""
    if record.get("processed", True) is not True:
        return None
    detections = record["detections"]
    roles = ("hand", "firstobject", "secondobject")
    valid = {}
    for i, d in enumerate(detections):
        role = d["class_id"]
        box = np.asarray(d["box"], float)
        score = float(d["score"])
        if (
            type(role) is not int
            or role < 0
            or role >= len(roles)
            or box.shape != (4,)
            or not np.isfinite(box).all()
            or not 0 <= score <= 1
            or np.any(box < 0)
            or box[2] > width
            or box[3] > height
            or (box[2:] <= box[:2]).any()
        ):
            raise ValueError("Invalid HOI-DETR detection")
        if score >= minimum:
            valid[i] = {
                "id": i,
                "role": roles[role],
                "box": box.tolist(),
                "score": score,
            }
    links = []
    for key, first, second in (
        ("hf", "hand", "firstobject"),
        ("fs", "firstobject", "secondobject"),
    ):
        for pair in record.get(key, ()):
            a, b = pair["a"], pair["b"]
            p = float(pair["prob"])
            if (
                type(a) is not int
                or type(b) is not int
                or not 0 <= a < len(detections)
                or not 0 <= b < len(detections)
                or not 0 <= p <= 1
            ):
                raise ValueError("Invalid HOI-DETR pair")
            if (
                a in valid
                and b in valid
                and valid[a]["role"] == first
                and valid[b]["role"] == second
                and p >= minimum
            ):
                links.append({"from": a, "to": b, "type": key, "score": p})
    return {"detections": list(valid.values()), "links": links}


class HandDetector:
    """Run the local MediaPipe detector on one RGB view, without inventing depth."""

    def __init__(self, crop=True, *, search_all=False):
        from realtime_safety.edgetam_tracker.hand_semantic_gate import (
            MediaPipeHandDetector,
            MediaPipeHandDetectorConfig,
        )

        cfg = MediaPipeHandDetectorConfig(
            static_image_mode=True,
            maximum_hands=2,
            minimum_detection_confidence=0.5,
            temporal_hold_frames=0,
            model_complexity=1,
            rotation_augmentation_degrees=(0, 90, -90, 180),
        )
        self.detector = MediaPipeHandDetector(cfg)
        self.detector.load()
        self.crop = crop
        self.search_all = search_all

    def detect(self, rgb):
        start = time.perf_counter()
        boxes = [v.bbox_xyxy.tolist() for v in self.detector.infer_rgb(rgb)]
        # A full-image detection may cover only one of two contacting hands.
        # In complete-search mode every existing crop still gets examined.
        if self.crop and (self.search_all or not boxes):
            h, w = rgb.shape[:2]
            crops = [(w // 3, 0), (w // 3, h // 5), (0, h // 5)]
            for x, y in crops:
                roi = np.ascontiguousarray(rgb[y : y + 4 * h // 5, x : x + 2 * w // 3])
                boxes.extend(
                    (v.bbox_xyxy + [x, y, x, y]).tolist()
                    for v in self.detector.infer_rgb(roi)
                )
                if boxes and not self.search_all:
                    break
        # Keep overlapping boxes: box NMS can suppress a second touching hand.
        # Consumers must use their union, never interpret box count as hand count.
        return boxes, round(1000.0 * (time.perf_counter() - start), 1)

    def close(self):
        self.detector.close()


def project(points, camera):
    pose = np.asarray(camera["base_from_chest"])
    q = (np.asarray(points) - pose[:3, 3]) @ pose[:3, :3]
    q = q[q[:, 2] > 0.08]
    if not len(q):
        return None
    uv = q @ np.asarray(camera["K"]).T
    pix = uv[:, :2] / uv[:, 2, None]
    return np.r_[pix.min(0), pix.max(0)]


def may_overlap(a, b):
    return b is not None and bool(
        np.all(np.asarray(a)[:2] <= b[2:]) and np.all(b[:2] <= np.asarray(a)[2:])
    )


def hand_evidence(boxes, camera, scene, route_xyz):
    """Associate human detections to compact 3-D boxes and the projected route."""
    geometry = bounds(scene["boxes_mm"])
    signs = np.array([(i & 1, (i // 2) & 1, (i // 4) & 1) for i in range(8)])
    witnesses = []
    path = project(route_xyz, camera)
    for box in boxes:
        matches = 0
        for lo, hi in geometry:
            if may_overlap(box, project(lo + signs * (hi - lo), camera)):
                matches += 1
        witnesses.append(
            {
                "box": list(map(float, box)),
                "map_boxes": matches,
                "route_view_overlap": may_overlap(box, path),
            }
        )
    return witnesses
