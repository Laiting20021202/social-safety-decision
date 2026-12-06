"""MoveIt adapter in an isolated Humble container. No actuator clients."""

import json
import sys
from pathlib import Path

from active.client import planning


def main():
    folder = Path("/tmp/check")
    folder.mkdir()
    for name in ("request.json", "native.urdf", "robot.srdf"):
        (folder / name).write_bytes((Path("/model") / name).read_bytes())
    with planning(folder, lambda: None) as client:
        print("PLANNER_READY", flush=True)
        for line in sys.stdin:
            command = json.loads(line)
            try:
                result = client.request(command, lambda: None)
            except ValueError as exc:
                result = {"error": str(exc)}
            print("CHECKED " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
