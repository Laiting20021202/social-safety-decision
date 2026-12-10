"""Observe a changing wrist view without taking ownership of either arm."""

import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def distance(a, b):
    return Rotation.from_matrix(a @ b.T).magnitude()


def novel(rotation, previous):
    if any(distance(rotation, r) < np.deg2rad(6) for r in previous):
        return False
    if len(previous) == 3:
        vectors = Rotation.from_matrix(
            np.stack([*previous[1:], rotation]) @ previous[0].T
        ).as_rotvec()
        if np.linalg.svd(vectors, compute_uv=False)[1] < 0.18:
            return False
    return True


class Selection:
    """Use optical orientation only to select samples, never as an arm command."""

    def __init__(self, previous):
        self.previous = previous
        self.window = []

    def update(self, pose):
        if pose is None or not novel(pose[0], self.previous):
            self.window.clear()
            return False
        r, d = pose[:2]
        if any(
            distance(r, old) > np.deg2rad(2) or d @ ray < np.cos(np.deg2rad(3))
            for old, ray in self.window
        ):
            self.window.clear()
        self.window.append((r, d))
        return len(self.window) >= 3


def seek(previous, seconds, solve):
    from hand_observe import next_rgb, source

    selection = Selection(previous)
    print("等待可用共視。僅讀雙鏡 RGB，不控制手臂、不提供停臂保護。", flush=True)
    with source() as feed:
        last = (0, 0)
        end = time.monotonic() + seconds
        report = 0
        count = 0
        while time.monotonic() < end:
            _, views, last, *_ = next_rgb(feed, last)
            count += 1
            images = [cv2.imdecode(np.frombuffer(v["jpeg"], "u1"), 1) for v in views]
            try:
                pose = solve(*images, views[0]["K"], views[1]["K"])
                reason = f"共視內點 {len(pose[2])}，等待穩定的新角度"
                if len(previous) == 3 and not novel(pose[0], previous):
                    reason = "需要另一旋轉軸的視角"
            except (ValueError, cv2.error) as exc:
                pose = None
                reason = str(exc)
            if selection.update(pose):
                print("連續三組共視通過，找到可採樣角度。", flush=True)
                return True
            if time.monotonic() >= report:
                print(f"觀察第 {count} 組。{reason}", flush=True)
                report = time.monotonic() + 3
    print(f"已觀察 {count} 組，本次未選到新角度。", flush=True)
    return False
