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
            if cls == 1 and np.max(hi - lo) > .30:
                continue  # Unresolved palm and background, retain the 2D overlay.
            candidates = ids[ids[:, 0] == cls]
            if not len(candidates):
                continue
            index = np.argmin(
                np.linalg.norm(candidates[:, 2:] - centers[component], axis=1)
            )
            track = int(candidates[index, 1])
            output.append((cls, track, (hi + lo) / 2, hi - lo + 0.012))
    return output


HELD_SIZE = np.array([.040, .150, .200])


def held_track(pose, chest, annotation):
    """Associate only a unique chest detection at the projected gripped pouch."""
    if annotation is None:
        return None
    from route_view import CORNERS
    eye = np.linalg.solve(chest["base_from_chest"], pose)
    xyz = (CORNERS * HELD_SIZE / 2) @ eye[:3, :3].T + eye[:3, 3]
    if xyz[:, 2].min() <= .09:
        return None
    uvz = xyz @ np.asarray(chest["K"]).T
    hull = cv2.convexHull((uvz[:, :2] / uvz[:, 2:]).astype("f"))
    height, width = chest["size"]
    image = np.float32([[0,0], [width,0], [width,height], [0,height]])
    area, visible = cv2.intersectConvexConvex(image, hull)
    if area < 60:
        return None
    # A near pouch may be cropped and its physical center off the image.
    moments = cv2.moments(visible)
    u, v = (moments[key] / moments["m00"] for key in ("m10", "m01"))
    matches = [int(track) for camera, cls, track, x, y, w, h in annotation.get("rectangles", [])
               if camera == 0 and cls == 0 and x <= u <= x+w and y <= v <= y+h]
    return matches[0] if len(matches) == 1 else None


def draw(markers, objects, *, held=None, track_id=None, stale=False, held_size=HELD_SIZE):
    from geometry_msgs.msg import Point
    from route_view import wireframe
    from visualization_msgs.msg import Marker

    items = [o for o in objects if held is None or o[:2] != (0, track_id)]
    if held is not None:
        items.append((2, 0, held[:3, 3], held_size))
    for cls, track, center, size in items:
        rotation = held[:3, :3] if cls == 2 else np.eye(3)
        if cls == 2:
            name = ("LAST GRIP" if stale else "HELD / FK") + (f" P{track_id}" if track_id is not None else "")
            color = (1., .68, .12) if stale else (.08, .94, .72)
        else:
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
                    for x, y, z in wireframe([(center, size, rotation)])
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
