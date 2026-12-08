"""Short image tracks. Only fresh detections are emitted, never extrapolated boxes."""

import cv2
import numpy as np


def components(mask):
    if mask is None:
        return []
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"))
    return [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h, _ in stats[1:]]


class Tracks:
    def __init__(self):
        self.previous = []
        self.next_id = 1
        self.stamp = 0

    def update(self, stamp, boxes, *, horizon=0.0):
        dt = (stamp - self.stamp) * 1e-9
        available = self.previous.copy() if 0 < dt <= 2.5 else []
        current = []
        for raw in boxes:
            box = np.asarray(raw, float)
            center = (box[:2] + box[2:]) / 2
            distances = [np.linalg.norm(item["center"] - center) for item in available]
            velocity = np.zeros(2)
            if distances and min(distances) <= max(
                90, np.linalg.norm(box[2:] - box[:2])
            ):
                old = available.pop(int(np.argmin(distances)))
                track = old["id"]
                velocity = (center - old["center"]) / dt
            else:
                track = self.next_id
                self.next_id += 1
            delta = velocity * horizon
            lo = np.maximum(0, np.floor((box[:2] + np.minimum(0, delta)) / 2))
            hi = np.minimum([320, 180], np.ceil((box[2:] + np.maximum(0, delta)) / 2))
            current.append(
                {
                    "id": track,
                    "center": center,
                    "delta": delta,
                    "rect": np.r_[lo, hi - lo].astype(int).tolist(),
                }
            )
        self.previous = current
        self.stamp = stamp
        return current
