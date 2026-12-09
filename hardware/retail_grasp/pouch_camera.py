"""Find distinct printed pouch faces in the two registered, live D415 images."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import time

import cv2
import numpy as np

from camera_registration import CAMERAS
from retail_observer import registration
from survey_camera import decode_frames, rgbd_subscription
from visual_pouch import FilmObserver, LENGTH, WIDTH, PouchPose, unproject


def lower_edge(pose, size, rgb, depth, k, extr, surface, pixels, fixture):
    """Follow the lower artwork to its visible film/background boundary in registered depth."""
    low = surface[:, 2] < -0.014
    if low.sum() < 8 or np.ptp(surface[low, 1]) < 0.034 or np.ptp(surface[low, 2]) < 0.017:
        return None
    H, inliers = cv2.findHomography(surface[low, 1:], pixels[low], cv2.RANSAC, 2.5)
    if H is None or inliers.sum() < 8:
        return None
    samples = []
    for y in np.linspace(-0.36 * WIDTH, 0.36 * WIDTH, 7):
        for shift in (0.0, 0.002, -0.002, 0.004, -0.004, 0.007, -0.007):
            local = np.array([[y, -0.5 * LENGTH + shift + h] for h in (0.002, -0.002, -0.005)])
            uv = cv2.perspectiveTransform(local[None].astype("f4"), H)[0]
            uv = np.rint(uv).astype(int)
            if (
                (uv < 1).any()
                or (uv[:, 0] >= depth.shape[1] - 1).any()
                or (uv[:, 1] >= depth.shape[0] - 1).any()
            ):
                continue
            colors = []
            zs = []
            for x, v in uv:
                colors.append(np.median(rgb[v - 1 : v + 2, x - 1 : x + 2], axis=(0, 1)))
                patch = depth[v - 1 : v + 2, x - 1 : x + 2]
                zs.append(float(np.median(patch[patch > 0.15])) if (patch > 0.15).sum() >= 5 else 0.0)
            if min(zs) <= 0.15:
                continue
            edge = unproject(uv[:1], np.array(zs[:1]), k, extr)[0] - 0.002 * pose.rotation[:, 2]
            local_edge = pose.rotation.T @ (edge - pose.center)
            if (
                abs(local_edge[0]) > 0.016
                or abs(local_edge[2] + 0.5 * size[1]) > 0.020
                or abs(local_edge[1] - y * size[0] / WIDTH) > 0.014
            ):
                continue
            # The two samples just outside the film must land on the registered shelf surface.
            deck_points = unproject(uv[1:], np.array(zs[1:]), k, extr)
            if not (
                np.all(np.abs(deck_points[:, 2] - fixture["deck_z_m"]) <= 0.010)
                and np.all(
                    (deck_points[:, 0] >= fixture["board_x_m"] - 0.210)
                    & (deck_points[:, 0] <= fixture["board_x_m"] + 0.006)
                )
                and np.all((deck_points[:, 1] >= -0.286) & (deck_points[:, 1] <= 0.026))
            ):
                continue
            x0, y0 = uv[2]
            h, w = depth.shape
            yp, xp = np.mgrid[max(0, y0 - 2) : min(h, y0 + 3), max(0, x0 - 2) : min(w, x0 + 3)]
            zp = depth[yp, xp]
            ok = (zp > 0.15) & (np.abs(zp - zs[2]) < 0.025)
            if ok.sum() < 12:
                continue
            patch = unproject(np.column_stack((xp[ok], yp[ok])), zp[ok], k, extr)
            _, spread, axes = np.linalg.svd(patch - patch.mean(axis=0), full_matrices=False)
            if spread[1] < 0.001 or abs(axes[-1, 2]) < 0.72:
                continue
            depth_step = min(abs(zs[1] - zs[0]), abs(zs[2] - zs[0])) > 0.009
            color_step = (
                min(np.linalg.norm(colors[i] - colors[0]) for i in (1, 2)) > 45
                and np.linalg.norm(colors[1] - colors[2]) < 27
            )
            if depth_step or color_step:
                samples.append((y, float(edge[2]), local_edge[2]))
                break
    if len(samples) < 3 or np.ptp([s[0] for s in samples]) < 0.040 or np.ptp([s[2] for s in samples]) > 0.016:
        return None
    return min(s[1] for s in samples)


class PrintedFaces:
    """Match the actual package artwork. Each physical image feature can support only one instance."""

    def __init__(self):
        self.model = FilmObserver()
        self.fixture = json.loads(Path(__file__).with_name("taught-route.json").read_text())["fixture"]
        # Cache a matcher per reference scale. Querying the whole frame finds a fallen
        # packet even when it is too far from a commanded upright orientation.
        self.matchers = []
        for points, desc in self.model.templates:
            matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=55))
            matcher.add([desc])
            matcher.train()
            self.matchers.append((points, matcher))

    def measure(self, bgr, mm, k, extr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        keys, desc = self.model.sift.detectAndCompute(gray, None)
        if desc is None:
            return []
        best = {}
        for points, matcher in self.matchers:
            for pair in matcher.knnMatch(desc, k=2):
                if len(pair) != 2 or pair[0].distance >= 0.79 * pair[1].distance:
                    continue
                hit = pair[0]
                score = hit.distance / max(pair[1].distance, 1.0)
                u, v = keys[hit.queryIdx].pt
                key = (round(u), round(v))
                if key not in best or score < best[key][0]:
                    best[key] = (score, points[hit.trainIdx], (u, v))
        if len(best) < 10:
            return []
        local = np.array([r[1] for r in best.values()])
        uv = np.array([r[2] for r in best.values()])
        image_local, image_uv = local, uv
        depth = mm.astype("f4") * 0.001
        results = []
        for _ in range(5):
            if len(uv) < 10:
                break
            H, inside = cv2.findHomography(local[:, 1:], uv, cv2.RANSAC, 3.5, maxIters=1800, confidence=0.99)
            if H is None or inside is None or inside.sum() < 10:
                break
            projected = cv2.perspectiveTransform(local[:, None, 1:].astype("f4"), H)[:, 0]
            use = inside.ravel().astype(bool) | (np.linalg.norm(projected - uv, axis=1) < 6.0)
            surface, pixels = local[use], uv[use]
            local, uv = local[~use], uv[~use]
            # A small repeated logo cannot locate an entire flexible packet.
            if (
                np.ptp(surface[:, 1]) < 0.036
                or np.ptp(surface[:, 2]) < 0.057
                or cv2.contourArea(cv2.convexHull(surface[:, 1:].astype("f4"))) < 0.0014
            ):
                continue
            xy = np.rint(pixels).astype(int)
            z = depth[xy[:, 1], xy[:, 0]]
            valid = (z > 0.15) & (z < 1.6)
            if valid.sum() < 8:
                continue
            a, b = surface[valid], unproject(pixels[valid], z[valid], k, extr)
            design = np.column_stack((a[:, 1:], np.ones(len(a))))
            rng = np.random.default_rng(51)
            good = np.zeros(len(b), bool)
            for _ in range(100):
                ix = rng.choice(len(b), 3, replace=False)
                if abs(np.linalg.det(design[ix])) < 0.00030:
                    continue
                basis = np.linalg.solve(design[ix], b[ix])
                inliers = np.linalg.norm(design @ basis - b, axis=1) < 0.006
                if inliers.sum() > good.sum():
                    good = inliers
            if (
                good.sum() < 10
                or np.ptp(a[good, 1]) < 0.033
                or np.ptp(a[good, 2]) < 0.060
                or np.min(a[good, 2]) > -0.014
                or np.max(a[good, 2]) < 0.015
                or cv2.contourArea(cv2.convexHull(a[good, 1:].astype("f4"))) < 0.0013
            ):
                continue
            basis = np.linalg.lstsq(design[good], b[good], rcond=None)[0]
            err = np.linalg.norm(design[good] @ basis - b[good], axis=1)
            scale = np.linalg.norm(basis[:2], axis=1)
            if (
                min(scale) < 0.72
                or max(scale) > 1.65
                or max(scale) / min(scale) > 1.25
                or np.sqrt(np.mean(err**2)) > 0.0045
            ):
                continue
            y, z = basis[:2] / scale[:, None]
            if abs(y @ z) > 0.20:
                continue
            x = np.cross(y, z)
            x /= np.linalg.norm(x)
            R = np.column_stack((x, np.cross(z, x), z))
            fit = PouchPose(basis[2] + 0.004 * x, R)
            if (extr[:3, 3] - fit.center) @ x > 0:
                continue
            size = scale * np.array([WIDTH, LENGTH])
            # A seam wrinkles differently from the header. Refit its own homography using
            # depth points from the same physical face, including lower matches outside
            # the upper artwork's 2-D planar fit.
            xy = np.rint(image_uv).astype(int)
            depths = depth[xy[:, 1], xy[:, 0]]
            world = unproject(image_uv, depths, k, extr)
            predicted = np.column_stack((image_local[:, 1:], np.ones(len(xy)))) @ basis
            near = (depths > 0.15) & (np.linalg.norm(world - predicted, axis=1) < 0.023)
            edge = lower_edge(fit, size, bgr, depth, k, extr, image_local[near], image_uv[near], self.fixture)
            results.append(
                dict(
                    pose=fit.matrix().round(7).tolist(),
                    size_m=size.tolist(),
                    edge_z_m=edge,
                    inliers=int(good.sum()),
                    rms_mm=float(1000 * np.sqrt(np.mean(err**2))),
                )
            )
        return results


def main():
    import rclpy
    from std_msgs.msg import String
    from shelf_feedback import POUCH_TOPIC, PROTOCOL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chest", type=Path, required=True)
    parser.add_argument("--left", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    transforms = {c: registration(getattr(args, c), c, verify_survey=True) for c in CAMERAS}
    chest_digest = hashlib.sha256(args.chest.read_bytes()).hexdigest()
    digest = hashlib.sha256(args.chest.read_bytes() + args.left.read_bytes()).hexdigest()
    from camera_registration import fit_registration

    error = max(
        fit_registration(json.loads(getattr(args, c).read_text())["survey"])["max_error_m"] for c in CAMERAS
    )
    algorithm = PrintedFaces()
    rclpy.init()
    node = rclpy.create_node("retail_pouch_vision")
    pub = node.create_publisher(String, POUCH_TOPIC, 1)
    frames = {}
    last_stamps = {}
    # Matching both full images takes longer than a camera period. Let ROS keep
    # pairing current exposures and replace the pending pair while the CPU is busy.
    worker = ThreadPoolExecutor(max_workers=1)
    latest = None
    running = None

    def match(pair):
        stamp = min(s[0] for s in pair.values())
        views = {c: algorithm.measure(*pair[c][1:], transforms[c]) for c in CAMERAS}
        return dict(
            protocol=PROTOCOL,
            frame_id="openarm_body_link0",
            stamp_ns=stamp,
            chest_sha256=chest_digest,
            calibration_sha256=digest,
            registration_error_m=error,
            views=views,
        )

    def dispatch():
        nonlocal running, latest
        if running is not None and running.done():
            try:
                result = running.result()
                if time.time_ns() - result["stamp_ns"] <= 500_000_000:
                    pub.publish(String(data=json.dumps(result, allow_nan=False)))
                else:
                    node.get_logger().warning("袋面量測已過期，等待新影格", throttle_duration_sec=3.0)
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                node.get_logger().warning(str(exc), throttle_duration_sec=3.0)
            running = None
        if running is None and latest is not None:
            running = worker.submit(match, latest)
            latest = None

    def receiver(camera):
        def frame(*messages):
            nonlocal latest
            try:
                shot = decode_frames(messages, CAMERAS[camera][0])
                if shot[0] <= last_stamps.get(camera, 0):
                    return
                last_stamps[camera] = shot[0]
                frames[camera] = shot
                if len(frames) != 2:
                    return
                if abs(frames["chest"][0] - frames["left"][0]) > 100_000_000:
                    del frames[min(frames, key=lambda c: frames[c][0])]
                    return
                latest = frames.copy()
                frames.clear()
                dispatch()
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                frames.clear()
                node.get_logger().warning(str(exc), throttle_duration_sec=3.0)

        return frame

    node.create_timer(0.015, dispatch)
    subs = [rgbd_subscription(node, site[0], receiver(c)) for c, site in CAMERAS.items()]
    try:
        rclpy.spin(node)
    finally:
        worker.shutdown(wait=True, cancel_futures=True)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
