"""A single setup RGB-D pair for the fixed B3 aisle. No scene graph or physics reads."""

import json
from pathlib import Path
import shutil

import cv2
import numpy as np

# Surveyed parking distance from the OpenArm base to the native B3 deck.
RACK_FRONT = .238


def measure(image, depth, k, pose, artwork):
    from scene import printed_face, support

    face, inliers = printed_face(image, artwork)
    v, u = np.indices(depth.shape)
    rays = np.dstack([u, v, np.ones_like(u)]) @ np.linalg.inv(k).T
    xyz = (rays*depth[..., None]) @ pose[:3, :3].T + pose[:3, 3]
    mask = np.zeros(depth.shape, "u1")
    cv2.fillConvexPoly(mask, np.int32(face), 1)
    x, y, z = xyz.transpose(2, 0, 1)
    usable = (depth > .16) & (depth < .85)
    print_points = xyz[usable & (cv2.erode(mask, np.ones((15, 15), "u1")) > 0)]
    if len(print_points) < 500 or np.ptp(print_points[:, 1]) < .11:
        raise ValueError("Incomplete B3 pouch survey")
    front, cy, mid = np.median(print_points, axis=0)
    front = float(np.quantile(print_points[:, 0], .05))
    inside = usable & (abs(y-cy) < .27) & (x > .18) & (x < front)
    samples = z[inside & (z < mid-.055) & (z > mid-.17)]
    counts, edges = np.histogram(samples, bins=np.arange(.04, .33, .003))
    h = edges[counts.argmax()] + .0015
    deck = xyz[inside & (abs(z-h) < .0035)]
    if len(deck) < 900 or np.ptp(deck[:, :2], axis=0).min() < .045:
        raise ValueError("B3 deck plane not measured")
    level = float(np.median(deck[:, 2]))
    if not .20 < level < .23 or not .318 < front < .36 or abs(cy+.056) > .025:
        raise ValueError("Outside surveyed B3 installation tolerance")
    cells, counts = np.unique(np.floor(deck[:, :2]/.01).astype(int), axis=0, return_counts=True)
    # The B3 price rail, overhead hooks, adjacent cans and rear limit form a
    # static keep-out envelope. The observed cells alone authorize support.
    scene = dict(fixture="x9-b3-037", deck_z_m=level, board_x_m=RACK_FRONT + .241,
                 visible_bounds_m=[[RACK_FRONT, cy-.59], [RACK_FRONT + .250, cy+.31]],
                 occupied_center_m=[front+.017, cy, level+.10], occupied_front_m=front,
                 points=dict(print=len(print_points), deck=len(deck), inliers=inliers),
                 obstacles=[])
    # Shorten the unsupported lean toward the existing row. Keep the
    # original lane as a fallback when the rear seam lacks survey coverage.
    offsets = (.050, .055, .060, .062, .064, .066, .067, .052)
    slots = [[front-dx, cy, level+.100] for dx in offsets]
    slots = [s for s in slots if support(deck, s)]
    if not slots:
        raise ValueError("No B3 slot with measured support")
    return scene, slots, cells[counts >= 5].tolist()


def calibrate(out, seed):
    import station
    target = out / "b3-survey"
    target.mkdir()
    for name in ("reference.jpg", "native.urdf"):
        shutil.copyfile(seed / name, target / name)
    robot = json.loads((seed / "request.json").read_text())
    archive = out / "rack.npz"
    with np.load(archive, allow_pickle=False) as frame:
        image = cv2.imdecode(frame["jpeg"], cv2.IMREAD_COLOR)
        k, pose = frame["K"], frame["pose"]
        scene, slots, cells = measure(image, frame["depth_mm"]*.001, k, pose, target / "reference.jpg")
        (target / "initial.jpg").write_bytes(frame["jpeg"].tobytes())
        chest = dict(K=k.tolist(), size=list(image.shape[:2]), base_from_chest=pose.tolist(),
                     print_scale_m=robot["chest"]["print_scale_m"])
        stamp = int(frame["stamp_ns"])
    shutil.copyfile(archive, target / "data.npz")
    request = dict(chest=chest, joints=robot["joints"], capture_sha256=station.digest(archive), stamp_ns=stamp,
                   scene=scene, slots=slots, deck_cells=cells, obstacles=[],
                   initial_sha256=station.digest(target / "initial.jpg"))
    (target / "request.json").write_text(json.dumps(request, allow_nan=False))
    print("X9 B3 survey", scene, slots, len(cells), flush=True)
    return target


def landmarks(survey, folder, request):
    import station
    path = folder / "data.npz"
    if station.digest(path) != request["capture_sha256"]:
        raise ValueError("B3 survey changed")
    with np.load(path, allow_pickle=False) as data:
        image = cv2.imdecode(data["jpeg"], cv2.IMREAD_COLOR)
        z, k, pose = data["depth_mm"]*.001, data["K"], data["pose"]
    v, u = np.indices(z.shape)
    rays = np.dstack((u, v, np.ones_like(u))) @ np.linalg.inv(k).T
    xyz = (rays*z[..., None]) @ pose[:3, :3].T + pose[:3, 3]
    # Match only static shelf features, excluding the restocked lane, invalid
    # depth and discontinuities. The wrist uses the calibrated FK mount.
    fixed = (abs(xyz[..., 1]-request["scene"]["occupied_center_m"][1]) > .105)
    fixed &= (z > .16) & (z < .82) & (xyz[..., 0] > .20)
    fixed &= (cv2.dilate(z, None)-cv2.erode(z, None)) < .012
    survey.sift = cv2.SIFT_create(nfeatures=2400, contrastThreshold=.018)
    pts, survey.desc = survey.sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                                                    fixed.astype("u1")*255)
    if len(pts) < 32:
        raise ValueError("Insufficient B3 scale landmarks")
    x, y = np.rint([p.pt for p in pts]).astype(int).T
    survey.xyz = xyz[y, x]
    survey.measured_board = None
    survey.holes = []
