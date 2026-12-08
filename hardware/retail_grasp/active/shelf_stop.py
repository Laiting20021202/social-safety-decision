"""Attended packet-one placement with one chest RGB-D measurement and a latching hand veto."""

import json
from pathlib import Path

from active.observer_trial import FILES, TRIAL, check_fixture


def measure_shelf(folder, data):
    import cv2
    import station
    from geometry import decode, rigid

    # Reuse only the fixed chest survey. Shelf height, support and occupied
    # volume must all come from the current aligned exposure.
    old = Path.home() / ".local/state/openarm-cod-grasp" / TRIAL / "active-data"
    for name, digest in FILES.items():
        if station.digest(old / name) != digest:
            raise ValueError("Changed fixed reference " + name)
    if station.digest(folder / "native.urdf") != FILES["native.urdf"]:
        raise ValueError("Changed V10 robot description")
    prior = json.loads((old / "request.json").read_text())
    chest = decode(data, "camera1", paired=False)
    matches = check_fixture(chest[0], chest[2], cv2.imread(str(old / "initial.jpg")),
                            prior["chest"], prior["scene"])
    return chest, rigid(prior["chest"]["base_from_chest"]), dict(
        shelf_stop=TRIAL, fixed_reference_matches=matches,
        depth_stamp_ns=int(data["camera1_stamps"][2]),
    )


def check_reference(plan):
    ref = plan.get("carry_reference", {})
    if (ref.get("packet") != 1 or ref.get("knots") != 22
            or not 19 <= ref.get("kept", 0) <= 22):
        raise ValueError("搬運段偏離第一包示教路線，停止本輪")


def verify(req, plan):
    if (req.get("shelf_stop") != TRIAL or req.get("active") is not True
            or req.get("fixed_reference_matches", 0) < 90
            or not req.get("slots") or not req.get("deck_cells")
            or not req.get("capture_sha256") or plan.get("capture_sha256") != req["capture_sha256"]
            or type(req.get("depth_stamp_ns")) is not int or req["depth_stamp_ns"] <= 0
            or abs(req["stamp_ns"] - req["depth_stamp_ns"]) > 25_000_000
            or any(k in req for k in ("lift_only", "attended_observer", "survey_rgb", "perception",
                                      "planning_only", "synthetic_fixture", "rgb_only", "wrist_rgb",
                                      "motion_authority"))):
        raise ValueError("Invalid shelf-stop RGB-D request")
    check_reference(plan["right_transfer"])
