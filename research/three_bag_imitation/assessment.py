"""Final row and free-standing contact checks, in the robot-base frame."""

import numpy as np


def posture(centers, rotations):
    # End-to-end direction accounts for bending; central film normal measures facing.
    axis = centers[-1] - centers[0]
    axis = axis / np.linalg.norm(axis)
    normal = rotations[len(rotations) // 2, :, 0]
    return {
        "face_yaw_deg": float(np.rad2deg(np.arctan2(normal[1], normal[0]))),
        "backward_lean_deg": float(np.rad2deg(np.arctan2(axis[0], axis[2]))),
        "side_tilt_deg": float(np.rad2deg(np.arctan2(axis[1], axis[2]))),
    }


def placement(
    limits,
    center,
    pose,
    bottom,
    deck,
    row_y,
    lift,
    bilateral,
    drift,
    support_windows,
    force,
):
    return {
        "lift": lift >= limits["minimum_lift_m"],
        "pinch": bilateral >= limits["minimum_bilateral_contact_ticks"],
        "facing": abs(pose["face_yaw_deg"]) <= limits["maximum_face_yaw_error_deg"],
        "row_y": abs(center[1] - row_y) <= limits["maximum_row_y_error_m"],
        "lean": limits["minimum_backward_lean_deg"]
        <= pose["backward_lean_deg"]
        <= limits["maximum_backward_lean_deg"],
        "side_tilt": abs(pose["side_tilt_deg"]) <= limits["maximum_side_tilt_deg"],
        "bottom": abs(bottom - deck) <= limits["maximum_bottom_deck_gap_m"],
        "deck_load": support_windows["deck"]
        == limits["support_windows_in_final_second"]
        and force["deck"] >= limits["minimum_reported_deck_impulse_ns"],
        "rear_load": support_windows["rear"]
        == limits["support_windows_in_final_second"]
        and force["rear"] >= limits["minimum_reported_rear_impulse_ns"],
        "stable": drift <= limits["maximum_final_one_second_drift_m"],
    }


def receiving_clear(tcp, source, centers):
    # Both the retreating tool and every issued packet have cleared the feeder footprint.
    return np.linalg.norm(np.asarray(tcp)[:2] - source[:2]) > 0.12 and all(
        np.linalg.norm(np.asarray(p)[:2] - source[:2]) > 0.12 for p in centers
    )
