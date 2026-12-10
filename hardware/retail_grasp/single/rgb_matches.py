"""Display-only temporal RGB correspondences. No pointmap, calibration or joint input."""

import json
import struct
import subprocess
import sys
import threading

import cv2
import numpy as np

HEADER = struct.Struct("!QQII")


def serve(model):
    import torch

    # Compare shared encoder features and trained temporal embeddings.
    # rgb_features skips both DPT heads in this checkpoint's default mode.
    if model.mode != "rgbd":
        raise ValueError("Unexpected temporal checkpoint mode")
    tokens = []
    hook = model.backbone.enc_norm.register_forward_hook(
        lambda _, inputs, output: tokens.append(output)
    )
    try:
        while header := sys.stdin.buffer.read(HEADER.size):
            a, b, n, m = HEADER.unpack(header)
            if not (a < b and 0 < n <= 2000000 and 0 < m <= 2000000):
                raise ValueError("Invalid RGB pair")
            images = [
                cv2.imdecode(np.frombuffer(sys.stdin.buffer.read(k), "u1"), 1)
                for k in (n, m)
            ]
            tokens.clear()
            embedding, _ = model.rgb_features(np.stack(images)[..., ::-1])
            x = tokens.pop().reshape(2, 768, -1).float()
            # Remove shared background response before comparing patch directions.
            x = torch.nn.functional.normalize(x - x.mean(1, keepdim=True), dim=-1)
            e = embedding.reshape(2, 768, 8).float()
            e = torch.nn.functional.normalize(e - e.mean(1, keepdim=True), dim=-1)
            sim = x[0] @ x[1].T + 0.1 * (e[0] @ e[1].T)
            best, target = sim.max(1)
            source = torch.arange(768, device=sim.device)
            ok = (best > 0.55) & (sim.argmax(0)[target] == source)
            pairs = torch.stack([source[ok], target[ok]], 1).cpu().tolist()
            print("RGB_MATCH", json.dumps([a, b, pairs]), flush=True)
    finally:
        hook.remove()


def transform(mask, pairs):
    """RANSAC on reciprocal patch centers inside one detected pouch."""
    if len(pairs) < 6:
        return None
    ij = np.asarray(pairs, int)
    if ij.min() < 0 or ij.max() >= 768:
        return None
    h, w = mask.shape
    xy = (np.stack([ij % 32, ij // 32], -1) + 0.5) * [w / 32, h / 24]
    x, y = xy[:, 0].astype(int).T
    matches = xy[mask[y, x] != 0]
    if len(matches) < 6:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(
        matches[:, 0].copy(), matches[:, 1].copy(), ransacReprojThreshold=9
    )
    if matrix is None or inliers.sum() < max(6, 0.55 * len(matches)):
        return None
    if not 0.65 <= np.linalg.det(matrix[:, :2]) <= 1.6:
        return None
    return matrix


class RGBMatcher:
    """One replaceable request per camera. Never block the observation loop."""

    def __init__(self):
        self.pending = [None, None]
        self.matches = [None, None]
        self.closed = threading.Event()
        self.process = None

    def __enter__(self):
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return self

    def run(self):
        import station

        try:
            cmd = [*station.gpu_command(None), "-i", station.IMAGE, "--rgb-matches"]
            if self.closed.is_set():
                return
            with subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE
            ) as p:
                self.process = p
                while not self.closed.wait(0.70):
                    for i, request in enumerate(self.pending):
                        if request is None:
                            continue
                        self.pending[i] = None
                        a, b, first, second = request
                        p.stdin.write(
                            HEADER.pack(a, b, len(first), len(second)) + first + second
                        )
                        p.stdin.flush()
                        for line in p.stdout:
                            if line.startswith(b"RGB_MATCH "):
                                s, t, pairs = json.loads(line.split(b" ", 1)[1])
                                if (s, t) != (a, b):
                                    raise ValueError("Wrong RGB correspondence stamps")
                                self.matches[i] = (a, b, pairs)
                                print("TEMPORAL_RGB", i, a, b, len(pairs), flush=True)
                                break
                        else:
                            raise RuntimeError("RGB worker exited")
        except (OSError, ValueError, RuntimeError) as error:
            print("Temporal RGB matcher unavailable", error, flush=True)

    def __exit__(self, *_):
        self.closed.set()
        self.thread.join(timeout=1)
        if self.thread.is_alive() and self.process is not None:
            self.process.terminate()
