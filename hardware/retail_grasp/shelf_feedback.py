"""Stationary, time-confirmed optical observations in the robot base frame."""

from collections import deque
from dataclasses import dataclass
import json
import time

import numpy as np
from scipy.spatial.transform import Rotation

from pouch_pose import ObservationPending

POUCH_TOPIC = "/cod_grasp/pouch_poses"
PROTOCOL = "openarm-printed-rgbd/1"
FRESH_NS = 500_000_000


@dataclass
class Film:
    pose: np.ndarray
    size: np.ndarray  # measured width and length of the printed film in metres
    edge: float | None  # observed lower edge height above base; None when occluded

    fit_error_m: float = 0.0

    def press_resolved(self, registration_error_m):
        return np.hypot(self.fit_error_m, registration_error_m) <= 0.003

    @classmethod
    def decode(cls, value):
        pose = np.asarray(value["pose"], dtype=float)
        size = np.asarray(value["size_m"], dtype=float)
        edge = value.get("edge_z_m")
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=2e-4)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1.0, atol=2e-4)
            or size.shape != (2,)
            or not np.isfinite(size).all()
            or not (0.080 < size[0] < 0.20 and 0.119 < size[1] < 0.28)
            or type(value.get("inliers")) is not int
            or value["inliers"] < 10
            or not 0 <= float(value["rms_mm"]) <= 4.5
            or (edge is not None and not np.isfinite(float(edge)))
        ):
            raise ValueError("袋面量測的幾何或品質不符")
        return cls(pose, size, None if edge is None else float(edge), 0.001 * float(value["rms_mm"]))


def tilt(pose):
    return float(np.degrees(np.arccos(np.clip(pose[2, 2], -1.0, 1.0))))


def distance(a, b):
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3]))


def angle(a, b):
    return float(np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))


def unique_matches(priors, views, anchored=()):
    """Reject competing assignments, reused artwork and disagreeing optical views."""
    found = {key: [] for key in priors}
    keys = list(priors)
    for faces in views:
        if not faces or not keys:
            continue
        costs = np.array([[distance(priors[k], f.pose) for f in faces] for k in keys])
        # Previously settled packets have a measured identity and can move slightly
        # when brushed. Associate these first. The new bag can settle toward the board
        # after opening, so its old held centre is a less precise prior.
        reserved = set()
        for known in (True, False):
            indices = [i for i, key in enumerate(keys) if (key in anchored) == known]
            available = [j for j in range(len(faces)) if j not in reserved]
            if not indices or not available:
                continue
            for i in indices:
                j = min(available, key=lambda col: costs[i, col])
                cost = costs[i, j]
                if cost > (0.018 if known else 0.080):
                    continue
                if any(costs[row, j] < cost + 0.006 for row in indices if row != i):
                    continue
                if any(costs[i, col] < cost + 0.008 for col in available if col != j):
                    continue
                if known and any(
                    costs[row, j] < cost + 0.006 for row in range(len(keys)) if keys[row] not in anchored
                ):
                    continue
                found[keys[i]].append(faces[j])
                reserved.add(j)
            if known:
                # A candidate close to an uncertain older identity cannot be reassigned.
                reserved.update(j for j in available if any(costs[i, j] < 0.018 for i in indices))
    out = {}
    for key, choices in found.items():
        if not choices:
            continue
        a = choices[0]
        if len(choices) > 1:
            b = choices[1]
            if (
                distance(a.pose, b.pose) > 0.012
                or angle(a.pose, b.pose) > 9.0
                or np.max(np.abs(a.size - b.size)) > 0.015
                or (a.edge is not None and b.edge is not None and abs(a.edge - b.edge) > 0.008)
            ):
                continue
            if a.edge is None:
                a = b
        out[key] = a
    names = list(out)
    ambiguous = set()
    for i, key in enumerate(names):
        for other in names[:i]:
            if distance(out[key].pose, out[other].pose) < 0.012:
                ambiguous.update((key, other))
    return {k: f for k, f in out.items() if k not in ambiguous}


class ShelfFeedback:
    def __init__(self, auto_session=None):
        self.auto_session=auto_session
        self.base_from_shelf=None
        self.frame='retail_observed_shelf' if auto_session else 'openarm_body_link0'
        self.history = deque(maxlen=14)
        self.calibration = None
        self.chest = None
        self.registration_error = None
        self.stamp = 0
        self.fallen = set()

    def receive(self, msg, now=None):
        now = time.time_ns() if now is None else now
        try:
            data = json.loads(msg.data)
            stamp = data["stamp_ns"]
            if type(stamp) is not int:
                raise ValueError("invalid capture timestamp")
            if stamp <= self.stamp:
                return
            if (
                data.get("protocol") != PROTOCOL
                or data.get("frame_id") != self.frame
                or not -30_000_000 <= now - stamp <= FRESH_NS
                or set(data["views"]) != {"chest", "left"}
            ):
                raise ValueError("invalid calibrated frame")
            digest = data["calibration_sha256"]
            chest = data["chest_sha256"]
            if any(len(t) != 64 or any(c not in "0123456789abcdef" for c in t) for t in (digest, chest)) or (
                self.calibration is not None and (digest, chest) != (self.calibration, self.chest)
            ):
                raise ValueError("外參在回合中改變")
            if self.auto_session:
                matrix = np.asarray(data["base_from_shelf"], dtype=float)
                if (digest != self.auto_session or chest != self.auto_session or matrix.shape!=(4,4)
                        or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0,0,0,1])
                        or not np.allclose(matrix[:3,:3].T @ matrix[:3,:3],np.eye(3),atol=1.e-5)
                        or abs(np.linalg.det(matrix[:3,:3])-1.)>1.e-5
                        or distance(matrix,np.eye(4))>.042 or angle(matrix,np.eye(4))>5.
                        or (self.base_from_shelf is not None and not np.allclose(self.base_from_shelf,matrix,atol=1.e-7,rtol=0))):
                    raise ValueError("本輪夾爪與貨架座標不符")
            error = float(data["registration_error_m"])
            if (
                not np.isfinite(error)
                or not 0 <= error <= 0.015
                or (not self.auto_session and self.registration_error is not None and self.registration_error != error)
            ):
                raise ValueError("外參誤差不符")
            views = []
            for c in ("chest", "left"):
                rows = data["views"][c]
                if not isinstance(rows, list) or len(rows) > 6:
                    raise ValueError("too many candidate instances")
                views.append([Film.decode(v) for v in rows])
            if stamp - self.stamp > FRESH_NS:
                self.history.clear()
            if self.auto_session: self.base_from_shelf=matrix.copy()
            self.registration_error = error
            self.calibration, self.chest, self.stamp = digest, chest, stamp
            self.history.append((stamp, views))
        except (KeyError, TypeError, ValueError, OverflowError):
            self.history.clear()

    def ready(self, chest, now):
        return bool(self.history and self.chest == chest and -30_000_000 <= now - self.stamp <= FRESH_NS)

    def poses(self, priors, required, standing, fixture, *, since=0, now=None, require_edge=(), anchored=()):
        now = time.time_ns() if now is None else now
        if self.fallen:
            raise RuntimeError(f"架上第 {sorted(self.fallen)} 包已觀測到倒落，保持停留")
        if not self.history or not -30_000_000 <= now - self.stamp <= FRESH_NS:
            raise ObservationPending("等待新鮮的雙機袋面觀測")
        recent = []
        falls = {}
        deck, board = fixture["deck_z_m"], fixture["board_x_m"]
        for tick, views in self.history:
            if tick < since or self.stamp - tick > 1_400_000_000:
                continue
            found = unique_matches(priors, views, anchored)
            stable = True
            for key in required:
                f = found.get(key)
                if f is None:
                    falls.pop(key, None)
                    stable = False
                    continue
                x, y, z = f.pose[:3, 3]
                if key in standing:
                    bad = (
                        tilt(f.pose) > 60.0
                        or z - deck < 0.040
                        or not (board - 0.210 <= x <= board + 0.006 and -0.286 <= y <= 0.026)
                    )
                    if bad:
                        first, count = falls.get(key, (tick, 0))
                        falls[key] = (first, count + 1)
                        if count + 1 >= 3 and tick - first >= 250_000_000:
                            self.fallen.add(key)
                            raise RuntimeError(f"架上第 {key} 包持續傾倒或超出架面，保持停留")
                    else:
                        falls.pop(key, None)
                    stable &= (
                        not bad
                        and tilt(f.pose) <= 30.0
                        and f.edge is not None
                        and abs(f.edge - deck) <= 0.013
                    )
                if key in require_edge and f.edge is None:
                    stable = False
            if not stable:
                recent.clear()
                continue
            if recent and any(
                distance(found[k].pose, recent[-1][1][k].pose) > 0.006
                or angle(found[k].pose, recent[-1][1][k].pose) > 4.0
                for k in required
            ):
                recent.clear()
            recent.append((tick, found))
        if len(recent) < 3 or recent[-1][0] - recent[0][0] < 250_000_000:
            raise ObservationPending("等待可區分的袋面、袋底或穩定站姿")
        # Also reject cumulative drift across the acceptance window.
        # The CPU observer can produce one *new, fresh* pair every 0.3–0.45 s.
        # Cover three exposures and a quarter second at either the real or mock rate.
        first = len(recent) - 3
        while first and recent[-1][0] - recent[first][0] < 250_000_000:
            first -= 1
        window = [f for _, f in recent[first:]]
        if any(
            distance(f[k].pose, window[-1][k].pose) > 0.007
            or angle(f[k].pose, window[-1][k].pose) > 5.0
            or np.max(np.abs(f[k].size - window[-1][k].size)) > 0.012
            or (k in standing or k in require_edge)
            and abs(f[k].edge - window[-1][k].edge) > 0.006
            for f in window
            for k in required
        ):
            raise ObservationPending("袋身仍在移動")
        return {k: recent[-1][1][k] for k in required}


def check_streams(inspect_shelf=False):
    """Observe the same two topics used by the NUC. This process publishes no commands."""
    import rclpy
    from std_msgs.msg import String
    from scene_guard import SceneGuard

    rclpy.init()
    node = rclpy.create_node("retail_visual_preflight")
    shelf = ShelfFeedback()
    scene = SceneGuard()
    node.create_subscription(String, POUCH_TOPIC, shelf.receive, 1)
    node.create_subscription(String, "/cod_grasp/observations", scene.receive, 1)
    from pathlib import Path

    fixture = json.loads(Path(__file__).with_name("taught-route.json").read_text())["fixture"]
    deadline = time.monotonic() + (20.0 if inspect_shelf else 10.0)
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if (
                shelf.ready(scene.digest, time.time_ns())
                and scene.clear()
                and node.count_publishers(POUCH_TOPIC) == 1
                and node.count_publishers("/cod_grasp/observations") == 1
            ):
                views = shelf.history[-1][1]
                counts = [len(v) for v in views]
                if inspect_shelf:
                    # This stationary operator check explicitly uses one pouch on an otherwise empty shelf.
                    x = fixture["board_x_m"]
                    candidates = [
                        f
                        for faces in views
                        for f in faces
                        if x - 0.210 <= f.pose[0, 3] <= x + 0.006
                        and -0.286 <= f.pose[1, 3] <= 0.026
                        and f.edge is not None
                    ]
                    if not candidates or any(
                        distance(f.pose, candidates[0].pose) > 0.012 for f in candidates
                    ):
                        continue
                    try:
                        seen = shelf.poses({1: candidates[0].pose}, {1}, {1}, fixture)
                    except ObservationPending:
                        continue
                    sample = seen[1]
                    status = (
                        "可評估輕推"
                        if sample.press_resolved(shelf.registration_error)
                        else "只做放置與站姿檢查"
                    )
                    print(
                        f"外參最大殘差 {1000 * shelf.registration_error:.1f} mm，袋面擬合 RMS {1000 * sample.fit_error_m:.1f} mm，{status}。"
                    )
                    print(
                        f"單包架面驗證通過。袋底 z={sample.edge:.3f} m，架面 z={fixture['deck_z_m']:.3f} m，"
                        f"袋身傾角 {tilt(sample.pose):.1f}°。"
                    )
                    return
                print(
                    f"雙機位外參、人手淨空、背板與袋面觀測通道已就緒。此影格印花候選 胸口 {counts[0]}，左側 {counts[1]}。"
                )
                print("通道就緒只確認量測在更新。每包的袋身、下緣及前包身分會在動作各階段重新檢查。")
                return
        if inspect_shelf:
            raise SystemExit("未能持續確認單包的印花、袋底與架面。請查看袋面可見度與核對外參。")
        raise SystemExit("未收到相符的雙機位標定、持續淨空及袋面觀測。請檢查 observe-visual 終端。")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shelf", action="store_true")
    check_streams(parser.parse_args().shelf)
