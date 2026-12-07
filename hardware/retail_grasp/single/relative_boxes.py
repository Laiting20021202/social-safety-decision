"""Attach two-class labels to the exact RGB exposure of a relative MASt3R surface."""

import cv2
import numpy as np


def boxes(xyz, uv, masks, ids):
    if len(xyz) != len(uv) or not len(uv):
        return []
    u, v = uv.T
    output = []
    for cls, mask in enumerate(masks):
        n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        valid = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
        samples = labels[v[valid], u[valid]]
        for component in range(1, n):
            if stats[component, 4] < 60:
                continue
            points = xyz[valid][samples == component]
            if len(points) < 8 or not np.isfinite(points).all():
                continue
            lo, hi = np.percentile(points, [1, 99], axis=0)
            candidates = ids[ids[:, 0] == cls]
            if not len(candidates):
                continue
            index = np.argmin(
                np.linalg.norm(candidates[:, 2:] - centers[component], axis=1)
            )
            track = int(candidates[index, 1])
            output.append((cls, track, (hi + lo) / 2, hi - lo + 0.012))
    return output


def draw(markers, objects):
    from geometry_msgs.msg import Point
    from route_view import wireframe
    from visualization_msgs.msg import Marker

    for cls, track, center, size in objects:
        name = ("Pouch P", "Hand H")[cls] + str(track)
        color = ((0.02, 0.29, 1.0), (1.0, 0.04, 0.03))[cls]
        for label in (False, True):
            mark = Marker(ns="relative_" + str(cls) + "_" + str(int(label)), id=track)
            mark.header.frame_id = "openarm_body_link0"
            mark.pose.orientation.w = 1.0
            mark.color.r, mark.color.g, mark.color.b, mark.color.a = (*color, 1.0)
            if label:
                mark.type = Marker.TEXT_VIEW_FACING
                mark.scale.z = 0.022
                mark.text = name
                mark.pose.position = Point(
                    x=float(center[0]),
                    y=float(center[1]),
                    z=float(center[2] + size[2] / 2 + 0.022),
                )
            else:
                mark.type = Marker.LINE_LIST
                mark.scale.x = 0.005
                mark.points = [
                    Point(x=float(x), y=float(y), z=float(z))
                    for x, y, z in wireframe([(center, size, np.eye(3))])
                ]
            markers.markers.append(mark)


def outlines(markers, annotation, pose, spatial):
    """Render current RGB rectangles immediately, even between cloud updates.

    Chest rectangles sit on a camera-facing image plane. The wrist inset is
    intentionally separate: its optical frame is not registered to the chest.
    Neither kind of marker conveys hand range or goes to the controller.
    """
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker

    if annotation is None:
        return
    k_inv = np.linalg.inv(annotation["K"])
    for camera, cls, track, x, y, w, h in annotation.get("rectangles", []):
        if camera == 0 and (cls, track) in spatial:
            continue
        uv = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]], float)
        if camera == 0:
            rays = np.c_[uv, np.ones(5)] @ k_inv.T
            xyz = pose[:3, 3] + (rays @ pose[:3, :3].T) * 0.36
        else:
            xyz = np.column_stack(
                [np.full(5, 0.25), 0.55 - uv[:, 0] * 0.0005, 0.56 - uv[:, 1] * 0.0005]
            )
        for caption in (False, True):
            m = Marker(ns=f"rgb_{camera}_{cls}_{int(caption)}", id=int(track))
            m.header.frame_id = "openarm_body_link0"
            m.pose.orientation.w = 1.0
            m.color.r, m.color.g, m.color.b, m.color.a = (
                (1.0, 0.04, 0.03, 1.0) if cls else (0.02, 0.29, 1.0, 1.0)
            )
            if caption:
                m.type = Marker.TEXT_VIEW_FACING
                m.text = (
                    ("WRIST 2D " if camera else "CHEST 2D ")
                    + ("H" if cls else "P")
                    + str(track)
                )
                m.scale.z = 0.019
                m.pose.position = Point(
                    x=float(xyz[0, 0]), y=float(xyz[0, 1]), z=float(xyz[0, 2] + 0.018)
                )
            else:
                m.type = Marker.LINE_STRIP
                m.scale.x = 0.006
                m.points = [
                    Point(x=float(a), y=float(b), z=float(c)) for a, b, c in xyz
                ]
            markers.markers.append(m)
