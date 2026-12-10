"""Verify live stereo after lifting the wrist, without changing the taught feed."""

import time

import cv2
import numpy as np

from route import JOINTS, LEFT_FINGER


def stereo_support(a, b, projections):
    if len(a) < 32 or len(a) != len(b):
        raise ValueError("Insufficient raised stereo matches")
    homogeneous = cv2.triangulatePoints(*projections, a.T, b.T)
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = homogeneous / homogeneous[3]
        good = np.isfinite(xyz).all(axis=0)
        for p, uv in zip(projections, (a, b)):
            x = (p @ xyz).T
            good &= (x[:, 2] > 0.1) & (x[:, 2] < 1.5)
            good &= np.linalg.norm(x[:, :2] / x[:, 2:] - uv, axis=1) <= 2
    if good.sum() < max(32, 0.65 * len(a)) or any(
        np.ptp(uv[good], axis=0).min() < 65 for uv in (a, b)
    ):
        raise ValueError("Raised stereo disagrees with the mounted cameras")
    return int(good.sum())


def measure(images, cameras):
    from geometry import features, matches

    views = [features(image) for image in images]
    (x, da), (y, db) = views
    ab, ba = matches(da, db), matches(db, da)
    indices = [(i, j) for i, j in ab.items() if ba.get(j) == i]
    if len(indices) < 32:
        raise ValueError("No shared texture after lift")
    i, j = np.asarray(indices).T
    support = stereo_support(x[i], y[j], [k @ t[:3] for k, t in cameras])
    return support


def confirm(task, report):
    from geometry import wrist_pose

    camera, player = task.vision, task.player
    wrist = camera.project.wrist_rgb
    chest = camera.chest
    epoch = player.scene_resumes
    deadline = time.monotonic() + 9

    def wait(job):
        while not job.done():
            player.wait(0.02)
            if player.scene_resumes != epoch or time.monotonic() >= deadline:
                job.cancel()
                raise ValueError("Raised stereo observation interrupted")
        return job.result()

    samples = 0
    after = time.time_ns()
    while time.monotonic() < deadline:
        player.wait(0.025)
        q, speed = player.monitor()
        stamps = camera.fresh_pair(synchronized=True)
        if (
            not stamps
            or min(stamps) <= after
            or abs(stamps[0] - stamps[1]) > 45_000_000
            or abs(player.last_stamp - min(stamps)) > 150_000_000
            or max(map(abs, speed[:-1])) > 0.045
        ):
            continue
        after = max(stamps)
        with camera.reader.lock:
            frames = [
                dict(camera.reader.decoded[n]).get(t)
                for n, t in zip(("camera1", "fixed_left"), stamps)
            ]
        if any(im is None for im in frames):
            continue
        if any(
            list(im.shape[:2]) != c["size"] for im, c in zip(frames, (chest, wrist))
        ):
            raise ValueError("Raised stereo camera geometry changed")
        side = wrist_pose(
            task.node.model,
            dict(zip((*JOINTS, LEFT_FINGER), [*q, camera.project.lf])),
            wrist["hand_from_wrist"],
        )
        cameras = [
            (np.asarray(c["K"]), np.linalg.inv(t))
            for c, t in ((chest, chest["base_from_chest"]), (wrist, side))
        ]
        try:
            support = wait(camera.pool.submit(measure, frames, cameras))
        except (ValueError, cv2.error) as exc:
            report("raised_stereo_rejected", reason=str(exc))
            samples = 0
            continue
        actual, speed = player.monitor()
        if (
            player.scene_resumes != epoch
            or max(map(abs, speed[:-1])) > 0.045
            or np.max(np.abs(np.subtract(q[:-1], actual[:-1]))) > 0.005
        ):
            raise ValueError("Robot moved during raised stereo measurement")
        samples += 1
        report("raised_stereo_verified", support=support, pair=stamps, count=samples)
        if samples == 3:
            return
    raise ValueError("No confirmed raised RGB geometry for pickup")
