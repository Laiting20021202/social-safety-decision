"""Regression checks for the native shoulder camera, independent of Isaac and the GPU."""
from math import cos, sin
from pathlib import Path

import numpy as np
import yaml

from shoulder import APERTURE_MM, EYE, FOCAL_MM, TARGET, shoulder_config


def test_rviz_matches_shoulder_and_preserves_ros_inputs(tmp_path):
    source = Path(__file__).with_name("grasp-test.rviz")
    output = shoulder_config(source, tmp_path / source.name)
    original = yaml.safe_load(source.read_text())
    actual = yaml.safe_load(output.read_text())
    view = actual["Visualization Manager"].pop("Views")["Current"]
    original["Visualization Manager"].pop("Views")
    assert actual == original
    assert actual["Visualization Manager"]["Global Options"]["Fixed Frame"] == "openarm_body_link0"
    assert view["Class"] == "openarm/Shoulder"
    assert view["Near Clip Distance"] == .03
    target = [view["Focal Point"][k] for k in "XYZ"]
    yaw, pitch = view["Yaw"], view["Pitch"]
    direction = np.array([cos(yaw) * cos(pitch), sin(yaw) * cos(pitch), sin(pitch)])
    np.testing.assert_allclose(target, TARGET)
    np.testing.assert_allclose(target + view["Distance"] * direction, EYE, atol=1e-8)
    assert view["Focal ratio"] == FOCAL_MM / APERTURE_MM == 17 / 36


def test_lamp_and_state_label_are_inside_the_shoulder_crop():
    from visualization_msgs.msg import Marker
    from shoulder import place_marker

    forward = np.subtract(TARGET, EYE)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    for kind, x, size in [(Marker.SPHERE, 43, 30), (Marker.TEXT_VIEW_FACING, 124, 25)]:
        marker = Marker(type=kind)
        place_marker(marker, x, 40, size)
        p = marker.pose.position
        a, b, depth = rotation @ (np.array([p.x, p.y, p.z]) - EYE)
        assert .03 < depth < .2
        scale = 960 * FOCAL_MM / APERTURE_MM / depth
        np.testing.assert_allclose([480 + a*scale, 270 + b*scale], [x, 40], atol=.01)
        np.testing.assert_allclose(marker.scale.z*scale, size)
        if kind == Marker.SPHERE:
            assert marker.scale.x == marker.scale.y == marker.scale.z
