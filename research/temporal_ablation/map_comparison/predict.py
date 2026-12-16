"""Run map comparators on archived causal observations before opening simulation truth."""

import argparse
import ctypes
import json
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SHAPE = (48, 64, 32)
# Convert from extended hand lattice to the scene grid as in replay.protect.
START = np.rint((np.array([0.10, -0.44, 0.08]) - [0.025, -0.64, 0.03]) / 0.0125).astype(int)
PRIMARY = ("single", "octomap", "bgk", "temporal")
METHODS = PRIMARY + ("bgk_1p5", "bgk_3", "temporal_bytes")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def protected(rows):
    mask = np.zeros((len(rows), *SHAPE), np.uint8)
    for i, row in enumerate(rows):
        local = np.asarray(row["on"]["cells"], dtype=int).reshape(-1, 3) - START
        assert len(local) == row["on"]["count"]
        keep = local[np.all((local >= 0) & (local < SHAPE), axis=1)]
        mask[i][tuple(keep.T)] = 1
    return mask


def fuse(lib, surface, free, mask):
    assert surface.shape == free.shape == mask.shape == (len(surface), *SHAPE)
    assert surface.dtype == free.dtype == mask.dtype == np.uint8
    assert len(surface) < (2**31 // np.prod(SHAPE)) and mask.flags.c_contiguous
    hit = surface > 76
    miss = (free > 0) & (surface < 31)
    labels = np.ascontiguousarray(hit.astype(np.int8) - miss.astype(np.int8))
    binary = np.ctypeslib.ndpointer(dtype=np.uint8, ndim=4, flags="C_CONTIGUOUS")
    signed = np.ctypeslib.ndpointer(dtype=np.int8, ndim=4, flags="C_CONTIGUOUS")
    funcs = ctypes.CDLL(str(lib.resolve()))
    signature = [ctypes.c_int, signed, binary, binary]
    funcs.octree.argtypes = signature
    funcs.kernel_map.argtypes = signature + [ctypes.c_double]
    funcs.octree.restype = funcs.kernel_map.restype = None
    out = np.empty_like(mask)
    funcs.octree(len(hit), labels, mask, out)
    yield "octomap", out.copy()
    for name, radius in (("bgk", 2.0), ("bgk_1p5", 1.5), ("bgk_3", 3.0)):
        funcs.kernel_map(len(hit), labels, mask, out, radius)
        yield name, out.copy()
    # Diagnostic only. Quantized inputs approximate the runtime's float update.
    state = np.zeros(SHAPE, np.float32)
    for i in range(len(hit)):
        current = surface[i].astype(np.float32) / 255.0
        updated = np.maximum(current, np.where(miss[i], 0.0, 0.97) * state).astype("f4")
        out[i] = np.rint(255 * updated) > 76
        np.copyto(state, updated, where=mask[i] == 0)
    yield "temporal_bytes", out


def packed(array):
    return np.packbits(array.reshape(len(array), -1), axis=1)


def visit(job):
    dense, output, name = job
    images = dense / "inputs" / name
    predictions = dense / "predictions" / name
    manifest, record, raw = (
        images / "inputs.json",
        predictions / "record.json",
        predictions / "outputs.npz",
    )
    src = json.loads(manifest.read_text())
    rows = json.loads(record.read_text())
    assert int(name) == src["n"] and len(rows) == len(src["frames"])
    times = np.array([r["t"] for r in rows], dtype=np.int64)
    warm = np.array([r["warm"] for r in rows], dtype=bool)
    assert (np.diff(times) > 0).all() and (np.diff(warm.astype(int)) <= 0).all()
    for r, f in zip(rows, src["frames"]):
        assert (r["t"], r["warm"]) == (f["t"], f["warm"])
        assert len(f["sha"]) == 2
        for camera, expected in enumerate(f["sha"]):
            assert digest(images / f"{r['t']}-{camera}.jpg") == expected
    mask = protected(rows)
    with np.load(raw) as z:
        surface, free, memory = z["surface"], z["free"], z["on_mem"]
        assert np.array_equal(surface, z["off_mem"]) and np.array_equal(surface[0], memory[0])
    result = {"single": packed(surface > 76), "temporal": packed(memory > 76)}
    for key, values in fuse(output / "fusion.so", surface, free, mask):
        result[key] = packed(values)
    assert set(result) == set(METHODS)
    dest = output / "maps" / (name + ".npz")
    np.savez_compressed(dest, t=times, warm=warm, **result)
    return {
        "attempt": int(name),
        "trial": src["trial"],
        "scored": int((~warm).sum()),
        "warmup": int(warm.sum()),
        "protected": int(mask.sum()),
        "rgb_pairs": len(rows),
        "manifest_sha": digest(manifest),
        "record_sha": digest(record),
        "inputs_sha": digest(raw),
        "maps_sha": digest(dest),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    (args.output / "maps").mkdir(exist_ok=True, parents=True)
    names = sorted(p.parent.name for p in (args.dense / "predictions").glob("*/record.json"))
    assert len(names) == 80
    with Pool(args.workers) as pool:
        info = []
        for result in pool.imap(visit, [(args.dense, args.output, name) for name in names]):
            info.append(result)
            if len(info) % 10 == 0:
                print(f"Predicted {len(info)} visits", flush=True)
    assert sum(r["scored"] for r in info) == 9620
    (args.output / "maps.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
