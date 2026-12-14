"""Isaac Sim 4.5 device for the unmodified OpenArm ROS controller and camera interfaces."""

import json
import os
from pathlib import Path
import time
import traceback

import numpy as np

OUT = Path("/out")
W, H = 640, 360
CAMERA_HZ = 15
STROKE_M_PER_SHAFT_RAD = .044 / -1.0472
# fixed_left D415 241222061342, 640x360 rectified colour CameraInfo.
WRIST_K = [[454.25796509, 0., 321.10986328], [0., 453.45068359, 175.54833984], [0., 0., 1.]]


class RGB:
    def __init__(self, name, intrinsics, *, measure_visibility=False):
        import rclpy
        from isaacsim.sensors.camera import Camera
        from pxr import UsdGeom
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, CompressedImage

        self.name = name
        self.node = rclpy.create_node(name, namespace="/camera")
        self.cam = Camera("/World/Sensor_"+name, resolution=(W, H))
        self.cam.initialize()
        lens = UsdGeom.Camera(self.cam.prim)
        self.k = np.asarray(intrinsics)
        focal = 18.
        lens.CreateFocalLengthAttr(focal)
        lens.CreateHorizontalApertureAttr(W*focal/self.k[0, 0])
        lens.CreateVerticalApertureAttr(H*focal/self.k[1, 1])
        lens.CreateClippingRangeAttr((.015, 6.))
        # RTX 4.5 pinhole is centred. Sample that render at the D415 principal point.
        y, x = np.mgrid[:H, :W].astype(np.float32)
        self.maps = (x + W/2 - self.k[0, 2], y + H/2 - self.k[1, 2])
        prefix = f"/camera/{name}/color/"
        self.pub = self.node.create_publisher(CompressedImage, prefix+"image_raw/compressed", qos_profile_sensor_data)
        self.info = self.node.create_publisher(CameraInfo, prefix+"camera_info", qos_profile_sensor_data)
        self.info_msg = CameraInfo(width=W, height=H, distortion_model="plumb_bob", d=[0.]*5,
                                   k=self.k.ravel().tolist(), r=np.eye(3).ravel().tolist(),
                                   p=np.c_[self.k, np.zeros(3)].ravel().tolist())
        self.survey = name == "camera1" and Path("/x9").is_dir()
        self.measure_visibility = measure_visibility
        if self.survey or self.measure_visibility:
            self.cam.add_distance_to_image_plane_to_frame()
        self.saved = False

    def pose(self, transform):
        from scipy.spatial.transform import Rotation
        self.transform = transform.copy()
        quat = Rotation.from_matrix(transform[:3, :3]).as_quat()[[3, 0, 1, 2]]
        self.cam.set_world_pose(position=transform[:3, 3], orientation=quat, camera_axes="ros")

    def expose(self, stamp, warmed):
        import cv2
        from sensor_msgs.msg import CompressedImage
        from std_msgs.msg import Header

        rgba = self.cam.get_rgba()
        if rgba is None or rgba.shape != (H, W, 4):
            return False
        frame = cv2.remap(rgba[:, :, 2::-1], *self.maps, cv2.INTER_LINEAR)
        if np.ptp(frame) < 3:
            return False
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if not ok:
            raise RuntimeError(f"JPEG encode failed for {self.name}")
        header = Header(stamp=stamp, frame_id=self.name+"_color_optical_frame")
        self.info_msg.header = header
        self.info.publish(self.info_msg)
        self.pub.publish(CompressedImage(header=header, format="jpeg", data=jpg.tobytes()))
        if warmed and not self.saved:
            if self.survey:
                depth = self.cam.get_depth()
                if depth is None or depth.shape != (H, W):
                    raise RuntimeError("Missing RTX chest survey")
                z = cv2.remap(depth, *self.maps, cv2.INTER_NEAREST)
                z = np.where(np.isfinite(z) & (z > 0) & (z < 6), z, 0.)
                # A single, synchronized setup exposure. Runtime topics remain RGB only.
                np.savez(OUT / "rack.npz", jpeg=jpg, depth_mm=np.rint(z*1000).astype("u2"),
                         K=self.k, pose=self.transform, stamp_ns=stamp.sec*10**9+stamp.nanosec)
                if not self.measure_visibility:
                    self.cam.remove_distance_to_image_plane_from_frame()
            (OUT / (self.name+".jpg")).write_bytes(jpg.tobytes())
            self.saved = True
        return True

    def visible_pixels(self, vertices):
        depth = self.cam.get_depth()
        if depth is None or depth.shape != (H, W):
            return None
        xyz = (vertices - self.transform[:3, 3]) @ self.transform[:3, :3]
        xyz = xyz[xyz[:, 2] > .015]
        pixels = np.rint(xyz[:, :2]/xyz[:, 2:] * self.k.diagonal()[:2] + [W/2, H/2]).astype(int)
        inside = (pixels >= 0).all(1) & (pixels < [W, H]).all(1)
        x, y = pixels[inside].T
        matched = abs(depth[y, x] - xyz[inside, 2]) <= .012
        return len(set(zip(x[matched], y[matched])))


def run(app):
    import carb
    import cv2
    from isaacsim.core.api import World
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.types import ArticulationAction
    from sim3d.grasp_workcell import openarm, workcell
    from isaacsim.core.utils.xforms import get_world_pose
    from omni.kit.viewport.utility import get_active_viewport
    from scipy.spatial.transform import Rotation
    from soft_packet import connect

    enable_extension("isaacsim.ros2.bridge")
    import rclpy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String

    cv2.setNumThreads(1)
    rclpy.init()
    node = rclpy.create_node("isaac_openarm_device")
    trial_file = OUT / "hand-trial.json"
    experiment = json.loads(trial_file.read_text()) if trial_file.is_file() else None
    checked_route = None

    def route_event(msg):
        nonlocal checked_route
        event = json.loads(msg.data)
        if event["event"] == "checked_carry":
            checked_route = event["route_id"]

    if experiment:
        node.create_subscription(String, "/cod_grasp/experiment", route_event, 10)
    request = json.loads(Path("/survey/request.json").read_text())
    rig = json.loads(Path("/camera-rig/camera-calibration.json").read_text())
    wrist_mount = np.array(rig["link_from_optical"][rig["camera_links"].index("openarm_left_hand")])
    world = World(stage_units_in_meters=1., physics_dt=1/120, rendering_dt=1/CAMERA_HZ)
    viewport = get_active_viewport()
    if viewport is not None:
        # The workstation uses RViz. Only the two sensor render products need RTX.
        viewport.updates_enabled = False
    # Preserve the original TAA setting for the stationary shelf survey.
    carb.settings.get_settings().set_int("/rtx/post/aa/op", 1)
    carb.settings.get_settings().set_bool("/rtx/post/motionblur/enabled", False)
    robot = openarm(world)
    packet, feed_center, feed_rotation, carriage = workcell(world, request, float(os.environ.get("OPENARM_FEED_OFFSET_MM", 0.)))
    visitor = None
    hand = os.environ.get("OPENARM_SIM_VISITOR", "none")
    if hand != "none":
        from types import SimpleNamespace
        if Path("/x9").is_dir():
            from sim3d.x9_visitor import Shopper
            visitor = Shopper(SimpleNamespace(world=world), 120, OUT, experiment)
        else:
            from sim3d.visitor import Visitor
            visitor = Visitor(SimpleNamespace(world=world), 120, OUT)
            visitor.mesh.MakeInvisible()
    world.get_physics_context().set_solver_type("TGS")
    world.reset()
    physics = connect([packet])
    with np.load(OUT / "anchor.npz") as data:
        names, initial = data["names"].tolist(), data["q"]
    dofs = list(robot.dof_names)
    indices = np.array([dofs.index(n) for n in names])
    finger_pairs = {n: [dofs.index(n), dofs.index(n[:-1]+"2")] for n in names if "finger" in n}
    target = robot.get_joint_positions().copy()
    target[indices] = initial
    for i, j in finger_pairs.values():
        target[j] = target[i]
    robot.set_joint_positions(target)
    robot.set_joint_velocities(np.zeros_like(target))
    # Initialize the free body after the USD articulation has assumed its
    # measured rest pose. No further pose writes to the arm or packet.
    robot.set_solver_position_iteration_count(48)
    robot.set_solver_velocity_iteration_count(12)
    ctl = robot.get_articulation_controller()
    kp, kd = np.full(len(dofs), 680.), np.full(len(dofs), 46.)
    driven, followers = np.array(list(finger_pairs.values())).T
    # Use the measured load/deflection slope of the real coupled gripper.
    calibration = json.loads(Path("/grasp/grip-response.json").read_text())
    kp[driven] = calibration["shaft_nm_per_m"] / abs(STROKE_M_PER_SHAFT_RAD)
    kd[driven] = 70.
    kp[followers], kd[followers] = 0., 0.
    ctl.set_gains(kps=kp, kds=kd)
    robot._articulation_view.set_max_efforts(np.full((1, len(driven)), 20.), joint_indices=driven)
    pub = node.create_publisher(JointState, "/robot_joint_states", 10)
    received = 0
    last_command_at = float("-inf")

    def command(msg):
        nonlocal received, last_command_at
        if len(msg.name) != len(msg.position) or set(msg.name) != set(names) or not np.isfinite(msg.position).all():
            raise ValueError("Invalid native actuator command")
        for name, position in zip(msg.name, msg.position):
            target[dofs.index(name)] = position
            if name in finger_pairs:
                target[finger_pairs[name][1]] = position
        received += 1
        last_command_at = time.monotonic()

    from rclpy.qos import QoSProfile
    node.create_subscription(JointState, "/robot_joint_commands", command, QoSProfile(depth=1))
    chest = RGB("camera1", request["chest"]["K"], measure_visibility=bool(experiment))
    wrist = RGB("fixed_left", WRIST_K, measure_visibility=bool(experiment))
    mount = np.array(request["chest"]["base_from_chest"])
    if Path("/x9").is_dir():
        mount[:3, :3] = mount[:3, :3] @ Rotation.from_euler("x", 12., degrees=True).as_matrix()
    chest.pose(mount)
    overview = None
    walkers = []
    if Path("/x9").is_dir():
        from sim3d.x9_store import Overview
        from sim3d.aisle_motion import shoppers
        walkers = shoppers(world.stage, Path("/x9"))
        overview = Overview(OUT)
        shoulder = Overview(OUT, shoulder=True)
    next_render = next_status = tick_due = start = time.monotonic()
    renders = steps = 0
    last_frame, rendered_packet = time.monotonic(), None
    entered = False
    visitor_target_logged = False
    startup_rest = None
    device_ready = False

    # Independent scoring stays on disk, outside the workstation ROS graph.
    import omni.physx
    from pxr import PhysicsSchemaTools, Usd, UsdGeom
    if experiment:
        import xml.etree.ElementTree as ET

        tree = ET.parse(OUT / "model/native.urdf")
        limits = {joint.attrib["name"]: joint.find("limit").attrib
                  for joint in tree.iter("joint") if joint.find("limit") is not None}
        lower, upper = (np.array([float(limits[name][end]) for name in names])
                        for end in ("lower", "upper"))
        encoder_roundoff = 1e-5
    contacts = set()
    actor_paths = {}

    def contact_report(headers, data):
        for header in headers:
            if not header.num_contact_data:
                continue
            ids = (header.actor0, header.actor1)
            for i in ids:
                if i not in actor_paths:
                    actor_paths[i] = str(PhysicsSchemaTools.intToSdfPath(i))
            pair = sorted(actor_paths[i] for i in ids)
            if not any("/OpenArm/" in name or "VisitorHand" in name or "Shopper" in name for name in pair) and not (packet.issued and any("/ShelfDeck" in name or "/B3_shelf/" in name or "/B3_tag_bar/" in name or "/ShelfPouch" in name for name in pair)):
                continue
            i = header.contact_data_offset
            if tuple(pair) not in contacts and any(sum(v*v for v in c.impulse) > 1e-14
                                                  for c in data[i:i+header.num_contact_data]):
                contacts.add(tuple(pair))

    reports = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact_report)
    measurements = (OUT / "physics.jsonl").open("w", buffering=1)
    static_hand = os.environ.get("OPENARM_SIM_HAND_PREVIEW") == "1"
    preview_flag = OUT / "preview-hand-visible"
    preview_motion = OUT / "preview-hand-motion"
    preview_truth = (OUT / "preview-exposures.jsonl").open("w", buffering=1) if static_hand or (overview and visitor) else None
    hand_scenario = "shelf-reach" if hand == "inside" else "outside-reach"
    preview_visible = False
    preview_requested = False
    playing_preview = False
    next_measurement = 0.
    right_hand = "/World/OpenArm/root_joint/openarm_right_hand"

    def physical_point(link, offset):
        p, quat = get_world_pose("/World/OpenArm/root_joint/" + link)
        return p + Rotation.from_quat(quat[[1, 2, 3, 0]]).apply(offset)

    def fingertip_points():
        return [physical_point("openarm_right_left_finger", [0., -.004359, .07958]).tolist(),
                physical_point("openarm_right_right_finger", [0., .004359, .07958]).tolist()]

    def hand_bounds():
        if hasattr(visitor, "hand_vertices"):
            vertices = visitor.hand_vertices
            return vertices.min(0).tolist(), vertices.max(0).tolist()
        transform = np.asarray(UsdGeom.Xformable(visitor.mesh).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        vertices = np.asarray(visitor.mesh.GetPointsAttr().Get()) @ transform[:3, :3] + transform[3, :3]
        return vertices.min(0).tolist(), vertices.max(0).tolist()

    def measurement():
        points, rotations = packet.state()
        boundary = packet.asset.boundary(points, rotations)
        bottom = packet.asset.band_ids == 0
        # The same material vertices at every sample, through bends and rotations.
        hem = bottom & (packet.asset.local[:, 2] <= packet.asset.local[bottom, 2].min() + .004)
        audit = dict(stamp_ns=time.time_ns(), pouch_center_m=points.mean(axis=0).tolist(),
                     pouch_lower_seam_m=boundary[hem].mean(axis=0).tolist(), pouch_bottom_band_m=points[0].tolist(),
                     pouch_rotation=rotations[len(rotations)//2].tolist(),
                     pouch_min_m=boundary.min(axis=0).tolist(), pouch_max_m=boundary.max(axis=0).tolist(),
                     deck_z_m=request["scene"]["deck_z_m"], renders=renders, native_commands=received,
                     physics_steps=steps, wall_s=time.monotonic()-start, visitor_entered=entered,
                     contacts=sorted(contacts), supplied=packet.issued,
                     finger_position_m=float(pos[indices[14]]), shaft_effort_nm=shaft_effort)
        if visitor is not None and visitor.start is not None:
            audit["visitor_min_m"], audit["visitor_max_m"] = hand_bounds()
        if experiment:
            audit["fingertips_m"] = fingertip_points()
            audit["pouch_surface_m"] = boundary[::max(1, len(boundary)//160)].round(5).tolist()
        return audit

    pickup = np.asarray(json.loads(Path("/grasp/taught-route.json").read_text())["packets"][0]["precision"]["pickup"])
    pos = robot.get_joint_positions()
    shaft_effort = 0.
    try:
        while app.is_running() and not (OUT / "stop").exists():
            rclpy.spin_once(node, timeout_sec=0.)
            if not packet.issued:
                # Supply once at the open receiving pose, as in the operator handoff.
                # Trigger only on measured device geometry, independently of application state.
                palm, orientation = get_world_pose(right_hand)
                r = Rotation.from_quat(orientation[[1, 2, 3, 0]]).as_matrix()
                tip = palm + r @ [0., 0., .08]
                if (np.linalg.norm(tip - pickup[:3, 3]) < .004 and pos[indices[14]] > .021
                        and np.linalg.norm(r - pickup[:3, :3]) < .12):
                    for support, position in carriage:
                        support.set_world_pose(position=position, orientation=support.get_world_pose()[1])
                    packet.supply(feed_center, feed_rotation)
                    print(json.dumps(dict(event="feed_supplied", stamp_ns=time.time_ns(), palm=palm.tolist())), flush=True)
            if static_hand:
                visible = preview_flag.is_file()
                if visible and not preview_requested:
                    playing_preview = preview_motion.is_file()
                    visitor.start = steps if playing_preview else steps - round(1.65 * visitor.hz)
                    visitor.natural_reach(steps, scenario=hand_scenario)
                    visitor.mesh.MakeVisible()
                    preview_visible = True
                elif not visible and preview_requested:
                    visitor.mesh.MakeInvisible()
                    visitor.start = None
                    preview_visible = False
                if playing_preview and visitor.start is not None:
                    visitor.natural_reach(steps, scenario=hand_scenario)
                    if visitor.start is None:
                        visitor.mesh.MakeInvisible()
                        preview_visible = False
                preview_requested = visible
            elif visitor is not None:
                # The visitor observes the moving packet in the scene. The
                # workstation receives only rendered pixels of this gesture.
                if packet.issued and not entered:
                    trigger = None
                    if experiment is None:
                        center = packet.state()[0].mean(axis=0)
                        ready = center[0] > .18 and center[2] > .16
                    else:
                        trigger = physical_point("openarm_right_hand", [0., 0., .08])
                        ready = (checked_route is not None and trigger[0] >= experiment["trigger_x_m"]
                                 and abs(trigger[1]+.233) <= .035 and abs(trigger[2]-.378) <= .040)
                    if ready:
                        visitor.start = steps
                        visitor.mesh.MakeVisible()
                        entered = True
                        speed = (dict(hand_speed_scale=visitor.hand_speed, physics_hz=visitor.hz,
                                      planned_approach_s=visitor.approach_duration,
                                      hand_center_m=visitor.hand_vertices.mean(axis=0).tolist())
                                 if experiment else {})
                        print(json.dumps(dict(event="visitor_enter", stamp_ns=time.time_ns(), step=steps,
                                              route_id=checked_route,
                                              trigger_m=trigger.tolist() if trigger is not None else None,
                                              **speed)), flush=True)
                if visitor.start is not None:
                    visitor.natural_reach(steps, scenario=hand_scenario)
                    if experiment and not visitor_target_logged and visitor.start is not None:
                        incoming = (steps-visitor.start)/visitor.hz
                        if incoming >= visitor.approach_duration:
                            visitor_target_logged = True
                            print(json.dumps(dict(event="visitor_reach_target", stamp_ns=time.time_ns(),
                                                  step=steps, duration_sim_s=incoming,
                                                  hand_center_m=visitor.hand_vertices.mean(axis=0).tolist())),
                                  flush=True)
                    if visitor.start is None:
                        if overview is None:
                            visitor.mesh.MakeInvisible()
                        print(json.dumps(dict(event="visitor_exit", stamp_ns=time.time_ns(), step=steps)), flush=True)
            ctl.apply_action(ArticulationAction(joint_positions=target))
            world.step(render=False)
            pos, vel, effort = robot.get_joint_positions(), robot.get_joint_velocities(), robot.get_measured_joint_efforts()
            measured = effort[indices].copy()
            # The pinned V10 ROS adapter exports finger position and publishes zero
            # for the two unmapped finger states. Actual PhysX effort is audit-only.
            shaft_effort = float(effort[finger_pairs[names[14]]].sum() * STROKE_M_PER_SHAFT_RAD)
            speeds = vel[indices].copy()
            for name in finger_pairs:
                measured[names.index(name)] = speeds[names.index(name)] = 0.
            positions = pos[indices].astype(float)
            if experiment:
                # PhysX may integrate a few microradians past a hard stop.
                # Preserve larger excursions for the unmodified driver gate.
                bounded = np.clip(positions, lower, upper)
                positions = np.where(abs(bounded - positions) <= encoder_roundoff, bounded, positions)
            feedback = JointState(name=names, position=positions.tolist(),
                                  velocity=speeds.astype(float).tolist(), effort=measured.astype(float).tolist())
            feedback.header.stamp = node.get_clock().now().to_msg()
            pub.publish(feedback)
            now = time.monotonic()
            if not device_ready:
                # The native controllers briefly initialize their joints at startup.
                # Advertise a ready device after their measured arm feedback has settled.
                if received and np.max(np.abs(vel[indices[:14]])) < .035:
                    if startup_rest is None:
                        startup_rest = now
                    device_ready = now - startup_rest >= .5
                else:
                    startup_rest = None
            if now >= next_render:
                xyz, quat = get_world_pose("/World/OpenArm/root_joint/openarm_left_hand")
                hand_frame = np.eye(4)
                hand_frame[:3, :3] = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
                hand_frame[:3, 3] = xyz
                wrist.pose(hand_frame @ wrist_mount)
                points, axes = packet.state()
                if (rendered_packet is None or np.max(abs(points-rendered_packet[0])) >= .00015
                        or np.max(abs(axes-rendered_packet[1])) >= .002):
                    packet.asset.update_visual(points, axes)
                    rendered_packet = points.copy(), axes.copy()
                for walker in walkers:
                    walker.update(steps / 120.)
                world.render()
                stamp = feedback.header.stamp
                captured = [cam.expose(stamp, renders >= 32) for cam in (chest, wrist)]
                if all(captured):
                    if (overview and renders >= 32 and not (OUT / "trial-state.json").exists()
                            and (not experiment or experiment["video"])):
                        overview.capture(stamp)
                        shoulder.capture(stamp)
                    if preview_truth is not None and not (OUT / "trial-state.json").exists():
                        shape = hand_bounds() if preview_visible or visitor.start is not None else None
                        exposure = dict(stamp_ns=stamp.sec * 10**9 + stamp.nanosec, hand_bounds_m=shape)
                        if experiment and shape is not None:
                            vertices = visitor.hand_vertices
                            exposure.update(physics_step=steps,
                                            hand_vertices_m=vertices.round(6).tolist(),
                                            fingertip_m=fingertip_points(),
                                            visible_pixels=[chest.visible_pixels(vertices), wrist.visible_pixels(vertices)])
                        print(json.dumps(exposure), file=preview_truth)
                    last_frame = now
                    if chest.saved and wrist.saved and not (OUT / "device.ready").exists():
                        # Keep the normal Kit pipeline so rendering does not block
                        # actuator feedback. Use spatial AA for moving hand edges.
                        settings = carb.settings.get_settings()
                        settings.set_int("/rtx/post/aa/op", 2)
                        print(json.dumps(dict(event="camera_render", aa=settings.get("/rtx/post/aa/op"),
                                              wait_idle=settings.get("/app/hydraEngine/waitIdle"),
                                              render_order=settings.get("/app/updateOrder/checkForHydraRenderComplete"))), flush=True)
                        (OUT / "device.ready").touch()
                elif now-last_frame > (2. if chest.saved and wrist.saved else 25.):
                    raise RuntimeError("Isaac could not render a valid chest and wrist RGB pair")
                renders += 1
                next_render = now + 1/CAMERA_HZ
            if now >= next_measurement and not (OUT / "trial-state.json").is_file():
                print(json.dumps(measurement(), allow_nan=False), file=measurements)
                contacts.clear()
                next_measurement = now + .1
            if now >= next_status:
                if device_ready and now - last_command_at < 2. and pub.get_subscription_count():
                    (OUT / "actuator-link.ready").touch()
                print(json.dumps(dict(physics_steps=steps, wall_s=round(now-start, 3), renders=renders, native_commands=received,
                                      max_displacement_rad=float(max(abs(initial[:14]-pos[indices[:14]]))),
                                      max_arm_speed_rad_s=float(np.max(np.abs(vel[indices[:14]]))),
                                      fastest_joint=names[int(np.argmax(np.abs(vel[indices[:14]])))],
                                      pouch_center_m=packet.state()[0].mean(axis=0).tolist())), flush=True)
                if (OUT / "trial.finished").is_file() and not (OUT / "trial-state.json").is_file():
                    (OUT / "trial-state.json").write_text(json.dumps(measurement(), allow_nan=False))
                next_status = now + 2.
            steps += 1
            # Recover render time with fixed PhysX substeps between exposures.
            # Drop a long startup stall instead of bursting historical feedback.
            tick_due = max(tick_due+1/120, time.monotonic()-.10)
            time.sleep(max(0., tick_due-time.monotonic()))
    finally:
        (OUT / "final-state.json").write_text(json.dumps(measurement(), allow_nan=False))
        measurements.close()
        if preview_truth is not None:
            preview_truth.close()
        del reports
        for camera in (chest, wrist):
            camera.node.destroy_node()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("198", "1"):
        raise SystemExit("Isaac grasp device requires localhost domain 198")
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": 640, "height": 360,
                         "anti_aliasing": 1, "multi_gpu": False})
    try:
        run(app)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        app.close()
