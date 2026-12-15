"""Shared shoulder projection in openarm_body_link0. No image input or ROS publications."""

import math

EYE = (.069, .155, .758)
TARGET = (.302, -.038, .300)
FOCAL_MM = 17.
APERTURE_MM = 36.


def shoulder_config(source, destination):
    """Change only the RViz view. Preserve displays and topics from the station."""
    import yaml

    x, y, z = (a - b for a, b in zip(EYE, TARGET))
    config = yaml.safe_load(source.read_text())
    current = config["Visualization Manager"]["Views"]["Current"]
    current.update({
        "Class": "openarm/Shoulder",
        "Distance": math.hypot(x, y, z),
        "Focal Point": dict(zip("XYZ", TARGET)),
        "Pitch": math.atan2(z, math.hypot(x, y)),
        "Yaw": math.atan2(y, x),
        "Near Clip Distance": .03,
        "Focal ratio": FOCAL_MM / APERTURE_MM,
    })
    destination.write_text(yaml.safe_dump(config, sort_keys=False))
    return destination


def place_marker(marker, u, v, height_px):
    """Position a native RViz annotation in the 960×540 crop, ahead of the robot."""
    import numpy as np

    forward = np.subtract(TARGET, EYE)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    depth = .15
    scale = depth / (960 * FOCAL_MM / APERTURE_MM)
    point = EYE + depth * forward + scale * ((u - 480) * right + (270 - v) * up)
    marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = map(float, point)
    marker.scale.z = height_px * scale
    if marker.type == marker.SPHERE:
        marker.scale.x = marker.scale.y = marker.scale.z
