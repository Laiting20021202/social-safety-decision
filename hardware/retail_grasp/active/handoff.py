"""Register the moving wrist RGB to the surveyed carton and independent deck openings."""

import hashlib

import cv2
import numpy as np


def dark_regions(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, _, stats, centers = cv2.connectedComponentsWithStats(np.uint8(gray <= 24))
    return np.array([c for c, (x, y, w, h, area) in zip(centers[1:], stats[1:])
                     if 80 <= area <= .04 * gray.size and min(w, h) >= 7 and area > .32*w*h]).reshape(-1, 2)


class FixtureProjection:
    """The board proposes camera poses. Two off-plane recesses distinguish the physical view."""

    def __init__(self, folder, req):
        from geometry import decode, project
        from scene import printed_face

        if req["scene"].get("fixture") == "x9-b3-037":
            from sim3d.x9_survey import landmarks
            landmarks(self, folder, req)
            return
        path = folder / "data.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != "c9cdea5f55d71502e170f514d460393fd15a25121e7593a17d6e87c18261262a":
            raise ValueError("Changed surveyed shelf geometry")
        with np.load(path, allow_pickle=False) as data:
            image, depth, k = decode(data, "camera1", paired=False)
        self.sift = cv2.SIFT_create(nfeatures=2400, contrastThreshold=.018)
        base = np.asarray(req["chest"]["base_from_chest"])
        scene = req["scene"]
        z = cv2.medianBlur(np.uint16(depth*1000), 5)*.001
        yy, xx = np.indices(z.shape)
        rays = np.dstack((xx, yy, np.ones_like(xx))) @ np.linalg.inv(k).T
        xyz = project(base, rays*z[:, :, None])
        deck = scene["deck_z_m"]
        _, cy, _ = scene["occupied_center_m"]
        board = ((abs(xyz[:, :, 0]-scene["board_x_m"]) < .014) & (abs(xyz[:, :, 1]-cy) < .32)
                 & (xyz[:, :, 2] > deck+.04) & (xyz[:, :, 2] < deck+.27) & (abs(z-depth) < .006))
        # Preserve the measured visible texture, including the opaque edge of the
        # stationary reference print. Feature matching below uses board-only pixels.
        measured = project(base, rays*depth[:, :, None])
        surface = (np.isfinite(depth) & (depth > 0) & (abs(measured[..., 0]-scene["board_x_m"]) < .014)
                   & (abs(measured[..., 1]-cy) < .32) & (measured[..., 2] > deck+.04)
                   & (measured[..., 2] < deck+.27))
        self.measured_board = image, depth, k, base, surface, scene["board_x_m"]
        face, _ = printed_face(image, folder / "reference.jpg")
        film = np.zeros(z.shape, "u1")
        cv2.fillConvexPoly(film, np.int32(face), 1)
        board &= cv2.dilate(film, np.ones((13, 13), "u1")) == 0
        pts, self.desc = self.sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), board.astype("u1")*255)
        pixel = np.array([p.pt for p in pts])
        x, y = np.rint(pixel).astype(int).T
        self.xyz = xyz[y, x].copy()
        # Assign board features to the one independently surveyed plane before IPPE.
        self.xyz[:, 0] = scene["board_x_m"]
        centers = dark_regions(image)
        direction = np.c_[centers, np.ones(len(centers))] @ np.linalg.inv(k).T @ base[:3, :3].T
        t = (deck-base[2, 3]) / direction[:, 2]
        world = base[:3, 3] + t[:, None]*direction
        lower, upper = np.asarray(scene["visible_bounds_m"])
        inside = (t > 0) & ((world[:, :2] > lower) & (world[:, :2] < upper)).all(axis=1)
        # A printed black patch lies above the deck. Reject it using the reference depth.
        u, v = np.rint(centers).astype(int).T
        inside &= (depth[v, u] == 0) | (xyz[v, u, 2] < deck-.006)
        self.holes = world[inside]

        # A visible side of the dark foam deck is an off-board landmark at several depths.
        # Find its actual lateral coordinate in the surveyed image before using it elsewhere.
        self.edges = []
        camera = np.linalg.inv(base)
        rotation = cv2.Rodrigues(camera[:3, :3])[0]
        xs = np.linspace(lower[0]+.01, upper[0]-.01, 16)
        for side, sign in ((lower[1], 1), (upper[1], -1)):
            options = []
            for y in np.arange(side-.020, side+.021, .002):
                line = np.c_[xs, np.full(len(xs), y), np.full(len(xs), deck)]
                strip = np.stack([line + [0, sign*.010, 0], line - [0, sign*.010, 0]])
                contrast = self.edge_support(image, strip, rotation, camera[:3, 3], k, None)
                options.append((contrast, strip))
            score, strip = max(options, key=lambda item: item[0])
            if score >= .6:
                self.edges.append(strip)

    @staticmethod
    def edge_support(image, strip, r, t, k, dist):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        uv = cv2.projectPoints(strip.reshape(-1, 3), r, t, k, dist)[0].reshape(2, -1, 2)
        x, y = np.rint(uv).astype(int).transpose(2, 0, 1)
        inside = ((x >= 0) & (y >= 0) & (x < gray.shape[1]) & (y < gray.shape[0])).all(axis=0)
        if inside.sum() < 8 or np.ptp(uv[0, inside], axis=0).max() < 50:
            return 0.
        inner, outer = gray[y[:, inside], x[:, inside]].astype(float)
        matched = (inner < 95) & (outer-inner > 24)
        return matched.sum() / len(inside)

    def board_matches(self, image):
        pts, desc = self.sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        if desc is None or len(desc) < 2:
            return np.empty((0, 3)), np.empty((0, 2))
        xy = np.float32([p.pt for p in pts])
        matcher = cv2.BFMatcher()
        forward = {a.queryIdx: a.trainIdx for a, b in matcher.knnMatch(self.desc, desc, k=2)
                   if a.distance < .80*b.distance}
        unique = {}
        for a, b in matcher.knnMatch(desc, self.desc, k=2):
            if a.distance < .80*b.distance and forward.get(a.trainIdx) == a.queryIdx:
                cell = tuple(np.int32(xy[a.queryIdx] / 3))
                if cell not in unique or a.distance < unique[cell].distance:
                    unique[cell] = a
        if len(unique) < 10:
            return np.empty((0, 3)), np.empty((0, 2))
        return self.xyz[[m.trainIdx for m in unique.values()]], xy[[m.queryIdx for m in unique.values()]]

    def locate(self, image, k, distortion):
        if len(self.holes) != 2:
            return None
        xyz, uv = self.board_matches(image)
        if len(xyz) < 10:
            return None
        _, mask = cv2.findHomography(xyz[:, 1:], uv, cv2.RANSAC, 3.)
        if mask is None or mask.sum() < 10:
            return None
        xyz, uv = xyz[mask.ravel() != 0], uv[mask.ravel() != 0]
        if np.ptp(uv, axis=0).min() < 45:
            return None
        return self.resolve(xyz, uv, k, distortion, image)

    def resolve(self, xyz, uv, k, distortion, image):
        # Two planar solutions can fit the same logo, yet place the real jaws far apart.
        # Compare both with independently observed deck features on this exact exposure.
        blobs = dark_regions(image)
        if not len(blobs):
            return None
        origin = xyz.mean(axis=0)
        local = np.c_[xyz[:, 1:]-origin[1:], np.zeros(len(xyz))]
        solved, rs, ts, _ = cv2.solvePnPGeneric(local, uv, k, distortion, flags=cv2.SOLVEPNP_IPPE)
        if not solved:
            return None
        candidates = []
        # Planar coordinates are [base_y, base_z, base_x], with the centroid as origin.
        for r, t in zip(rs, ts):
            rotation = cv2.Rodrigues(r)[0][:, [2, 0, 1]]
            r = cv2.Rodrigues(rotation)[0]
            t = t.reshape(3) - rotation @ origin
            if ((np.vstack((xyz, self.holes)) @ rotation[2]) + t[2]).min() <= .09:
                continue
            residual = np.linalg.norm(cv2.projectPoints(xyz, r, t, k, distortion)[0][:, 0] - uv, axis=1)
            if np.quantile(residual, .9) > 4.5:
                continue
            holes = cv2.projectPoints(self.holes, r, t, k, distortion)[0][:, 0]
            distances = np.linalg.norm(holes[:, None] - blobs, axis=2)
            h, w = image.shape[:2]
            visible = ((holes > [7, 7]) & (holes < [w-7, h-7])).all(axis=1)
            if not visible.any() or (distances[visible].min(axis=1) > 14).any():
                continue
            if len(set(distances[visible].argmin(axis=1))) != visible.sum():
                continue
            if not any(self.edge_support(image, edge, r, t, k, distortion) >= .60 for edge in self.edges):
                continue
            camera = np.eye(4)
            camera[:3, :3], camera[:3, 3] = rotation, t
            candidates.append(np.linalg.inv(camera).tolist())
        if not candidates:
            return None
        return dict(K=k.tolist(), size=list(image.shape[:2]), candidates=candidates, margin_m=.040)
