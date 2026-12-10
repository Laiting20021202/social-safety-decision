"""Verify a hand candidate against measured, textured carton pixels at this exposure."""

import cv2
import numpy as np


def exposure_joints(history, stamp):
    rows = sorted(history, key=lambda row: row[0])
    i = np.searchsorted([r[0] for r in rows], stamp)
    if i < len(rows) and rows[i][0] == stamp:
        return np.asarray(rows[i][1])
    if not 0 < i < len(rows):
        return None
    (a, qa), (b, qb) = rows[i-1:i+1]
    if max(stamp-a, b-stamp) > 25_000_000:
        return None
    return np.asarray(qa) + (np.asarray(qb) - qa) * ((stamp-a)/(b-a))


class SurveyedCarton:
    def __init__(self, image, depth, k, base, board, board_x):
        self.rgb, self.depth, self.k, self.board = image, depth, k, board
        self.chest_from_base = np.linalg.inv(base)
        self.x = board_x

    def covers(self, image, shape, k, base_from_eye, distortion):
        height, width = image.shape[:2]
        pixels = np.asarray(shape[:21]) * [width / 320, height / 180]
        if pixels.shape != (21, 2) or not np.isfinite(pixels).all():
            return False
        margin = np.ceil([width/40, height/22.5]).astype(int)
        (x, y), (x1, y1) = np.clip([np.floor(pixels.min(0))-margin, np.ceil(pixels.max(0))+margin],
                                  [0, 0], [width, height]).astype(int)
        footprint = np.zeros((y1-y, x1-x), 'u1')
        cv2.fillConvexPoly(footprint, cv2.convexHull(np.rint(pixels - [x, y]).astype('i4')), 1)
        mask = cv2.dilate(footprint, np.ones((5, 5), 'u1')).astype(bool)
        # A clipped landmark cannot prove an entire hand candidate is printed texture.
        if not mask.any() or mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
            return False
        ring = cv2.dilate(mask.astype('u1'), np.ones((9, 9), 'u1')) == 0
        ring[:3] = ring[-3:] = ring[:, :3] = ring[:, -3:] = False
        if ring.sum() < 40 or mask.sum() < 40:
            return False
        yy, xx = np.mgrid[y:y1, x:x1]
        uv = np.stack((xx, yy), axis=-1).astype('f4')
        rays = cv2.undistortPoints(uv.reshape(-1, 1, 2), k, distortion).reshape(*xx.shape, 2)
        directions = np.dstack((rays, np.ones_like(xx))) @ base_from_eye[:3, :3].T
        origin = base_from_eye[:3, 3]
        if np.any(np.abs(directions[..., 0]) < .05):
            return False
        dist = (self.x - origin[0]) / directions[..., 0]
        to_chest = self.chest_from_base
        origin_c = to_chest[:3, :3] @ origin + to_chest[:3, 3]
        d = directions @ to_chest[:3, :3].T
        if np.any(d[..., 2] <= .05):
            return False
        h, w = self.depth.shape
        for step in range(8):
            xyz = origin_c + d * dist[..., None]
            if np.any(dist <= 0) or np.any(xyz[..., 2] <= .03):
                return False
            projected = xyz @ self.k.T
            coords = (projected[..., :2] / projected[..., 2:]).astype('f4')
            if step == 7:
                break
            ix, iy = np.rint(coords).astype(int).transpose(2, 0, 1)
            z = self.depth[np.clip(iy, 0, h-1), np.clip(ix, 0, w-1)]
            if not np.isfinite(z[mask]).all() or np.any(z[mask] <= 0):
                return False
            dist += np.clip((z - xyz[..., 2])/d[..., 2], -.05, .05)
        # The entire footprint must be on measured carton, including bilinear neighbours.
        if not np.all(self._on_board(coords[mask])):
            return False
        current = cv2.GaussianBlur(image[y:y1, x:x1], (3, 3), 0).astype('f4')
        if current[mask].std(axis=0).max() < 18 or current[ring].std(axis=0).max() < 12:
            return False
        flat = current[ring].ravel()
        flat -= flat.mean()
        norm = np.linalg.norm(flat)
        best, reference, shift = .90, None, None
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                mapped = cv2.remap(self.rgb, coords + np.float32([dx, dy]), None, cv2.INTER_LINEAR)
                blurred = cv2.GaussianBlur(mapped, (3, 3), 0).astype('f4')
                sample = blurred[ring].ravel()
                sample -= sample.mean()
                score = float(flat @ sample / max(norm * np.linalg.norm(sample), 1.))
                if score > best:
                    best, reference, shift = score, blurred, [dx, dy]
        if reference is None or not np.all(self._on_board(coords[mask] + shift)):
            return False
        bias = np.clip(np.median(current[ring] - reference[ring], axis=0), -18, 18)
        a, b = reference[mask], current[mask]
        return bool(a.std(axis=0).max() >= 18 and np.abs(a + bias - b).max() < 30
                    and np.corrcoef(a.ravel(), b.ravel())[0, 1] > .98)

    def _on_board(self, uv):
        x, y = np.floor(uv).astype(int).T
        h, w = self.board.shape
        if x.min() < 0 or x.max()+1 >= w or y.min() < 0 or y.max()+1 >= h:
            return False
        return self.board[y, x] & self.board[y, x+1] & self.board[y+1, x] & self.board[y+1, x+1]
