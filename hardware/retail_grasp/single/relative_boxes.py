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


def preview_objects(latest, annotation, now):
    """Keep matched RViz boxes between GPU results, never extend control freshness."""
    if latest is None or annotation is None:
        return []
    arrival, stamp, state, _ = latest
    # The overlay must still match a current detection in the same camera.
    # Measure both deadlines from the original samples, never from a redraw.
    if not (0 <= now - arrival < 2.4 and 0 <= now - float(annotation["arrival"]) <= .48
            and 0 <= int(annotation["stamps"][0]) - stamp < 2_400_000_000):
        return []
    return visible_objects(state, annotation)


def visible_objects(state, annotation):
    """2D detections stay in their image panes. Only matched surfaces enter RViz."""
    if state is None or annotation is None:
        return []
    centers = {(int(i), int(t)): np.array(xy) for i, t, *xy in annotation.get("ids", [])}
    visible = set()
    for i, t, *xy in state.get("centers", []):
        key = (int(i), int(t))
        if key in centers and np.linalg.norm(centers[key] - xy) < 18:
            visible.add(key)
    return [obj for obj in state.get("objects", []) if obj[:2] in visible]
