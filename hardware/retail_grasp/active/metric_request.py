"""Mark a completed, capture-bound local request for the 3-D controller."""

import json
import sys
from pathlib import Path


def main(folder):
    path = folder / "request.json"
    req = json.loads(path.read_text())
    if req.get("rgb_only"):
        raise ValueError("Relative RGB surfaces cannot authorize --temporal-3d")
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "single"))
    import station

    if station.digest(folder / "data.npz") != req["capture_sha256"]:
        raise ValueError("3D request has a different survey capture")
    station.temporal_sources()
    req["perception"] = "temporal3d"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(req, allow_nan=False))
    tmp.replace(path)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
