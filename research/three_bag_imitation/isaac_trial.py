"""Isaac Sim 4.5 contact rollout of the learned, three-packet stocking motion."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--asset", type=Path, required=True)
p.add_argument("--urdf", type=Path, required=True)
p.add_argument("--model", type=Path, required=True)
p.add_argument("--release-model", type=Path, required=True)
p.add_argument("--fixture", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--seeds", nargs="+", type=int, default=[21])
p.add_argument("--video", action="store_true")
p.add_argument("--motion-policy", choices=("recorded","measured","centered","seam"), default="recorded")
p.add_argument("--condition", choices=("nominal", "compliance", "lag", "combined", "drop", "miss"), default="nominal")
p.add_argument("--grip-policy", choices=("adaptive", "reference"), default="adaptive")
args = p.parse_args()
fingerprints = {
    "rollout_sha256": hashlib.sha256(Path(__file__).with_name("rollout.py").read_bytes()).hexdigest(),
    "policy_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
    "release_calibration_sha256": hashlib.sha256(
        args.release_model.read_bytes()
    ).hexdigest(),
    "limits_sha256": hashlib.sha256(
        Path(__file__).with_name("qualification.json").read_bytes()
    ).hexdigest(),
    "urdf_sha256": hashlib.sha256(args.urdf.read_bytes()).hexdigest(),
    "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
}
from grip_response import __file__ as response_module

grip_dir = Path(response_module).parent
for name, file in {"grip_response_sha256": grip_dir / "grip-response.json",
                   "response_code_sha256": Path(response_module), "grip_code_sha256": grip_dir / "grip.py",
                   "transport_sha256": Path(__file__).with_name("transport_feedback.py"),
                   "tracking_sha256": grip_dir / "tracking.py",
                   "native_profile_sha256": grip_dir / "trajectory_profile.py",
                   "native_export_sha256": Path(__file__).with_name("export_native.py"),
                   "pouch_body_sha256": Path(__file__).with_name("thin_pouch") / "laminate_body.py",
                   "pouch_profile_sha256": Path(__file__).with_name("thin_pouch") / "semirigid_pouch.py",
                   "trial_sha256": Path(__file__)}.items():
    fingerprints[name] = hashlib.sha256(file.read_bytes()).hexdigest()

from isaacsim import SimulationApp

simulation_app = SimulationApp(
    {"headless": True, "width": 800, "height": 512, "renderer": "RayTracedLighting"}
)

import cv2
import carb
import numpy as np
import omni.physx
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.api.robots import Robot
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.sensors.camera import Camera
from pxr import (
    Gf,
    PhysicsSchemaTools,
    PhysxSchema,
    Sdf,
    UsdGeom,
    UsdLux,
    UsdPhysics,
    UsdShade,
)
from scipy.spatial.transform import Rotation

from openarm_sim.isaac_scene import IsaacSceneBuilder
from soft_packet import CENTRES, Packet, connect
from assessment import placement, posture, receiving_clear
from transport_feedback import TransportFeedback, drive_targets
from tracking import TrackingProgress
from trajectory_profile import FINGER_SPEED, Profile, taught_arm_rate
from export_native import compact
from policy import ARM, Arm, Policy, smooth
from rollout import (
    SOURCE_Z,
    Target,
    observed_slot,
    reference,
    phases,
    targets,
    home_paths,
)

HZ = 120
ROOT = "/World/OpenArm/root_joint/"
ASSET = Path(__file__).with_name("cod_snack_reference.jpg")


def quat(R):
    return Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]


def aim(eye, target):
    z = np.asarray(target) - eye
    z = z / np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def color(c):
    return np.array(c, dtype=float)


def surface(stage, name="PrintedFilm", image=ASSET):
    path = "/World/Materials/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.57)
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Photo")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(image)))
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def bind_physics(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        material, UsdShade.Tokens.strongerThanDescendants, "physics"
    )
    c = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    c.CreateContactOffsetAttr(0.0007)
    c.CreateRestOffsetAttr(0.0)
    c.CreateTorsionalPatchRadiusAttr(0.009)
    c.CreateMinTorsionalPatchRadiusAttr(0.006)


class Trial:
    def __init__(self, world, seed, video):
        self.world, self.seed, self.video = world, seed, video
        stage = world.stage
        self.phase = "settle"
        self.tick = 0
        self.bag = 0
        self.contacts = {}
        self.touched = {}
        self.trace = []
        self.log = []
        self.phase_contacts = {}
        self.limits = json.loads(
            Path(__file__).with_name("qualification.json").read_text()
        )["success"]
        self.audit_start = None
        self.support = [{"deck": set(), "rear": set()} for _ in range(3)]
        self.support_impulse = [{"deck": 0.0, "rear": 0.0} for _ in range(3)]
        self.maximum_bend = np.zeros(3)
        self.wrong_contacts = set()
        self.bilateral = {}
        self.shadow_captures = []
        self.lift_contacts = [dict(left=[], right=[]) for _ in range(3)]
        self.contact_points = []
        self.transport = TransportFeedback()
        self.finger_impulses = {}
        self.bilateral_streak = 0
        self.disturbance_observed = set()
        self.phase_start = 0
        self.paused_drive = None
        self.grip_events = []
        self.failure_reason = None
        self.adaptive = args.grip_policy == "adaptive"
        self.film = None
        self.width, self.height = 800, 512
        self.arm = Arm(args.urdf)
        self.policy = Policy(args.model)
        self.release_model = json.loads(args.release_model.read_text())
        self.fixture = json.loads(args.fixture.read_text())
        rng = np.random.default_rng(seed)
        offsets = rng.uniform([-0.003, -0.006, -0.04], [0.003, 0.006, 0.04], (3, 3))
        self.src, self.dest = targets(self.fixture, offsets)
        self.nominal, _ = targets(self.fixture, np.zeros((3, 3)))
        # Reserve the original material draw so archived seed-to-pad settings replay exactly.
        rng.bit_generator.advance(1)
        self.parameters = dict(
            offsets=offsets.tolist(), friction=float(rng.uniform(0.62, 0.85))
        )

        def box(name, centre, size, rgb):
            obj = world.scene.add(
                FixedCuboid(
                    "/World/" + name,
                    name=name,
                    position=color(centre),
                    size=1.0,
                    scale=color(size),
                    color=color(rgb),
                )
            )
            contact = PhysxSchema.PhysxCollisionAPI.Apply(obj.prim)
            contact.CreateContactOffsetAttr(0.0008)
            contact.CreateRestOffsetAttr(0.0)
            return obj

        board = self.fixture["board_x_m"]
        deck = self.fixture["deck_z_m"]
        box("Floor", [0, 0, -0.49], [2.0, 2.0, 0.04], [0.31, 0.32, 0.32])
        box("Base", [0, 0, -0.235], [0.16, 0.15, 0.47], [0.31, 0.34, 0.36])
        box(
            "PickupDesk",
            [0.04, self.nominal[0].centre[1] - 0.035, SOURCE_Z - 0.015],
            [0.23, 0.35, 0.03],
            [0.88, 0.86, 0.82],
        )
        # A low strip supports the long edge and leaves the filled gripping area exposed.
        feed = self.nominal[0].centre
        box(
            "ReceivingEdge",
            [feed[0] + 0.015, feed[1], SOURCE_Z + 0.018],
            [0.009, 0.17, 0.036],
            [0.035, 0.037, 0.037],
        )
        box(
            "DisplayFoam",
            [board - 0.102, -0.13, deck - 0.020],
            [0.204, 0.30, 0.04],
            [0.20, 0.21, 0.21],
        )
        box(
            "BackPanel",
            [board + 0.009, -0.13, deck + 0.130],
            [0.018, 0.33, 0.26],
            [0.19, 0.15, 0.12],
        )
        front = UsdGeom.Mesh.Define(stage, "/World/BoardGrain")
        front.CreatePointsAttr(
            [
                (board - 0.0001, y, z)
                for y, z in [
                    (0.035, deck - 0.020),
                    (-0.295, deck - 0.020),
                    (-0.295, deck + 0.26),
                    (0.035, deck + 0.26),
                ]
            ]
        )
        front.CreateFaceVertexCountsAttr([4])
        front.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        front.CreateDoubleSidedAttr(True)
        UsdGeom.PrimvarsAPI(front).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        ).Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
        UsdShade.MaterialBindingAPI.Apply(front.GetPrim()).Bind(
            surface(stage, "BoardGrain", Path(__file__).with_name("wood.jpg"))
        )
        for j in range(4):
            x = board - 0.05 - 0.107 * (j // 2)
            y = -0.031 - 0.17 * (j % 2)
            v = UsdGeom.Cube.Define(stage, f"/World/FoamMark{j}")
            v.CreateSizeAttr(1.0)
            v.AddTranslateOp().Set((x, y, deck + 0.0001))
            v.AddScaleOp().Set((0.019, 0.019, 0.0001))
            v.CreateDisplayColorAttr([(0.075, 0.075, 0.075)])
        UsdLux.DomeLight.Define(stage, "/World/Ambient").CreateIntensityAttr(640.0)
        key = UsdLux.DistantLight.Define(stage, "/World/Key")
        key.CreateIntensityAttr(1450.0)
        UsdGeom.Xformable(key).AddRotateXYZOp().Set((25.0, -28.0, -15.0))
        mat = UsdShade.Material.Define(stage, "/World/Materials/Grip")
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(self.parameters["friction"] + 0.15)
        api.CreateDynamicFrictionAttr(self.parameters["friction"])
        api.CreateRestitutionAttr(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr(
            "average"
        )
        add_reference_to_stage(str(args.asset), "/World/OpenArm")
        for prim in list(stage.Traverse()):
            if prim.IsInstance():
                prim.SetInstanceable(False)
        for prim in stage.Traverse():
            name = prim.GetName()
            path = str(prim.GetPath())
            if "/OpenArm/" not in path:
                continue
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
            if prim.IsA(UsdPhysics.PrismaticJoint) and "finger_joint" in name:
                if "finger_joint2" in name:
                    prim.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, "rotY")
                drive = UsdPhysics.DriveAPI.Apply(prim, "linear")
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(4000.0)
                drive.CreateDampingAttr(70.0)
                drive.CreateMaxForceAttr(10.0)
            if prim.IsA(UsdPhysics.RevoluteJoint):
                UsdPhysics.DriveAPI.Apply(prim, "angular").CreateTypeAttr("force")
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                c = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                c.CreateContactOffsetAttr(0.0007)
                c.CreateRestOffsetAttr(0.0)
                if "right_" in path and "_finger/" in path:
                    bind_physics(prim, mat)
        IsaacSceneBuilder._apply_srdf_collision_filters(stage, ROOT.rstrip("/"))
        for side, sign in [("left", 1), ("right", -1)]:
            pad = UsdGeom.Cube.Define(
                stage, ROOT + "openarm_right_" + side + "_finger/PinchPad"
            )
            pad.CreateSizeAttr(1.0)
            pad.AddTranslateOp().Set((0.0, -sign * 0.0052, 0.058))
            pad.AddScaleOp().Set((0.028, 0.009, 0.038))
            pad.CreateDisplayColorAttr([(0.08, 0.095, 0.095)])
            UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
            bind_physics(pad.GetPrim(), mat)
        self.robot = world.scene.add(
            Robot(prim_path="/World/OpenArm/root_joint", name="openarm")
        )
        surface(stage)
        reverse = UsdShade.Material.Define(stage, "/World/Materials/ReverseFilm")
        shader = UsdShade.Shader.Define(stage, "/World/Materials/ReverseFilm/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            (0.76, 0.71, 0.61)
        )
        reverse.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        box("OffCellStorage", [3.0, 0.0, -0.025], [1.0, 1.0, 0.05], [0.5, 0.5, 0.5])
        self.packets = [
            Packet(
                stage,
                i,
                seed * 10 + i,
                np.array([2.8 + 0.17 * i, 0.0, 0.06]),
                self.src[i].rotation,
            )
            for i in range(3)
        ]
        self.parameters["materials"] = [o.spec for o in self.packets]
        self.supply_events = []

        def cam(name, eye, target, res, aperture, focal):
            c = Camera("/World/" + name, resolution=res)
            c.set_world_pose(
                position=color(eye),
                orientation=quat(aim(color(eye), target)),
                camera_axes="ros",
            )
            lens = UsdGeom.Camera.Get(stage, "/World/" + name)
            lens.CreateHorizontalApertureAttr(10 * aperture)
            lens.CreateVerticalApertureAttr(10 * aperture * res[1] / res[0])
            lens.CreateFocalLengthAttr(10 * focal)
            lens.CreateClippingRangeAttr((0.02, 5.0))
            return c

        self.over = cam(
            "Overview",
            [-0.65, -1.18, 0.72],
            [0.105, -0.14, 0.37],
            (800, 512),
            2.0,
            1.78,
        )
        self.top = cam(
            "ShelfOverhead",
            [board - 0.030, -0.135, 0.69],
            [board - 0.029, -0.135, deck],
            (800, 512),
            2.0,
            2.78,
        )
        self.top.set_world_pose(
            position=color([board - 0.030, -0.135, 0.69]),
            orientation=quat(
                np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
            ),
            camera_axes="ros",
        )
        self.side = cam(
            "LeftExternal",
            [-0.025, 0.30, 0.48],
            [0.16, -0.22, 0.155],
            (640, 360),
            2.0,
            1.42,
        )
        Tleft = np.array(self.fixture["left_base_from_optical"])
        self.side.set_world_pose(
            position=Tleft[:3, 3], orientation=quat(Tleft[:3, :3]), camera_axes="ros"
        )
        self.chest = Camera("/World/Chest", resolution=(640, 360))
        T = np.array(self.fixture["chest_base_from_optical"])
        self.chest.set_world_pose(
            position=T[:3, 3], orientation=quat(T[:3, :3]), camera_axes="ros"
        )
        lens = UsdGeom.Camera.Get(stage, "/World/Chest")
        lens.CreateHorizontalApertureAttr(20.0)
        lens.CreateVerticalApertureAttr(11.25)
        lens.CreateFocalLengthAttr(20.0 * 454.66 / 640)
        lens.CreateClippingRangeAttr((0.02, 5.0))
        context = world.get_physics_context()
        context.set_solver_type("TGS")
        world.reset()
        self.names = list(self.robot.dof_names)
        self.ri = [self.names.index(n) for n in ARM]
        self.li = [self.names.index(n.replace("right", "left")) for n in ARM]
        self.grip = [
            self.names.index("openarm_right_finger_joint" + str(i)) for i in [1, 2]
        ]
        self.lgrip = [
            self.names.index("openarm_left_finger_joint" + str(i)) for i in [1, 2]
        ]
        self.robot.set_solver_position_iteration_count(48)
        self.robot.set_solver_velocity_iteration_count(12)
        self.control = self.robot.get_articulation_controller()
        kp = np.full(len(self.names), 680.0)
        kd = np.full(len(self.names), 46.0)
        # A softer pad reduces effective prismatic stiffness. This is a
        # simulation stress range; the measured shaft calibration is separate.
        kp[self.grip] = 1750.0 if args.condition in ("compliance", "combined") else 4000.0
        self.parameters["effective_jaw_stiffness_n_per_m"] = float(kp[self.grip][0])
        kd[self.grip] = 70.0
        self.control.set_gains(kps=kp, kds=kd)
        self.robot._articulation_view.set_max_efforts(
            np.array([[10.0, 10.0]]), joint_indices=np.array(self.grip)
        )
        self.q = np.array(self.robot.get_joint_positions())
        self.q[self.ri] = np.clip(self.policy.start_q, self.arm.lower, self.arm.upper)
        self.q[self.li] = self.policy.left_q[:7]
        self.q[self.grip] = 0.006
        self.q[self.lgrip] = float(self.policy.left_q[7])
        self.robot.set_joint_positions(self.q)
        self.robot.set_joint_velocities(np.zeros_like(self.q))
        self.flex_physics = connect(self.packets)
        self.feed_edge = (feed[0] + 0.015 - 0.009 / 2, feed[1])
        self.packets[0].rest_on_edge(self.src[0], SOURCE_Z, *self.feed_edge)
        self.supply_events.append(dict(bag=1, tick=0, source="first packet presented"))
        self.sub = (
            omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
                self.contact
            )
        )
        if self.video:
            for c in (self.over, self.side, self.chest, self.top):
                c.initialize()
            for _ in range(12):
                world.render()
            self.film = cv2.VideoWriter(
                str(args.out / f"seed-{seed}-raw.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                15,
                (1200, 512),
            )
            if not self.film.isOpened():
                raise RuntimeError("Video writer failed")
        self.hold(0.7)
        if self.video:
            stage.GetRootLayer().Export(str(args.out / "three-bag.usda"))

    def contact(self, headers, data):
        for head in headers:
            if not head.num_contact_data:
                continue
            a, b = sorted(
                str(PhysicsSchemaTools.intToSdfPath(i))
                for i in (head.actor0, head.actor1)
            )
            impulse = sum(
                np.linalg.norm(list(c.impulse))
                for c in data[
                    head.contact_data_offset : head.contact_data_offset
                    + head.num_contact_data
                ]
            )
            if impulse < 1e-8:
                continue
            key = a + "|" + b
            self.contacts[key] = self.contacts.get(key, 0) + 1
            self.phase_contacts[key] = self.phase_contacts.get(key, 0) + 1
            if (
                "/OpenArm/" in key
                and "/Pouch" in key
                and f"/Pouch{self.bag + 1}/" not in key
            ):
                self.wrong_contacts.add((self.bag + 1, self.phase, key))
            if self.audit_start is not None and self.tick >= self.audit_start:
                for i, load in enumerate(self.support):
                    pouch = f"/Pouch{i + 1}/"
                    if pouch not in key:
                        continue
                    if "/DisplayFoam" in key:
                        vertical = sum(
                            abs(c.impulse[2])
                            for c in data[
                                head.contact_data_offset : head.contact_data_offset
                                + head.num_contact_data
                            ]
                        )
                        if vertical > 1e-8:
                            load["deck"].add(self.tick)
                            self.support_impulse[i]["deck"] += vertical
                    rear = "/BackPanel" if i == 0 else f"/Pouch{i}/"
                    if rear in key:
                        horizontal = sum(
                            abs(c.impulse[0])
                            for c in data[
                                head.contact_data_offset : head.contact_data_offset
                                + head.num_contact_data
                            ]
                        )
                        if horizontal > 1e-8:
                            load["rear"].add(self.tick)
                            self.support_impulse[i]["rear"] += horizontal
            for side in ["left", "right"]:
                if (
                    f"/Pouch{self.bag + 1}" in key
                    and f"openarm_right_{side}_finger" in key
                ):
                    self.touched[side] = self.tick
                    normal_impulse = sum(abs(np.dot(list(point.impulse), list(point.normal)))
                                         for point in data[head.contact_data_offset:head.contact_data_offset + head.num_contact_data])
                    self.finger_impulses[side] = self.finger_impulses.get(side, 0.) + normal_impulse
                    if self.phase == "lift":
                        actor = a if "/Pouch" in a else b
                        band = int(actor.rsplit("/Band", 1)[1])
                        for point in data[head.contact_data_offset:head.contact_data_offset + head.num_contact_data]:
                            weight = float(np.linalg.norm(list(point.impulse)))
                            if weight > 1e-8:
                                self.contact_points.append((side, band, list(point.position), weight))
        if self.bag < 3 and all(
            self.tick - self.touched.get(s, -1000) <= 2 for s in ["left", "right"]
        ):
            self.bilateral[self.bag] = self.bilateral.get(self.bag, 0) + 1

    def step(self):
        elapsed = (self.tick - self.phase_start) / HZ
        if self.phase == "carry" and self.bag == 0 and args.condition in ("lag", "combined") and .7 <= elapsed < 1.25:
            if self.paused_drive is None:
                self.paused_drive = self.robot.get_joint_positions()[self.ri].copy()
        else:
            self.paused_drive = None
        issued = drive_targets(self.q, self.ri, self.grip, args.condition, self.phase, elapsed,
                               self.bag == 0, self.paused_drive, self.transport.extra_close)
        if self.bag == 0 and self.phase == "carry" and self.paused_drive is not None:
            self.disturbance_observed.add("actuator_lag")
        if self.bag == 0 and self.phase == "carry" and elapsed >= 1.2:
            if args.condition in ("compliance", "combined"):
                self.disturbance_observed.add("preload_relaxation")
            if args.condition == "drop":
                self.disturbance_observed.add("forced_loss")
        if self.bag == 0 and self.phase == "close" and args.condition == "miss":
            self.disturbance_observed.add("missed_pickup")
        self.robot.apply_action(ArticulationAction(joint_positions=issued))
        capture = self.video and self.tick % 8 == 0
        self.finger_impulses.clear()
        self.world.step(render=False)
        loaded = all(self.tick - self.touched.get(side, -1000) <= 2 for side in ("left", "right"))
        self.bilateral_streak = self.bilateral_streak + 1 if loaded else 0
        measured_force = HZ * min(self.finger_impulses.get(side, 0.) for side in ("left", "right"))
        if self.phase == "lift" and loaded:
            self.transport.lift_loads.append(measured_force)
        if self.adaptive and self.phase in ("carry", "align") and self.failure_reason is None:
            width = float(self.robot.get_joint_positions()[self.grip].mean())
            requested = max(.0002, float(self.q[self.grip].mean()) - self.transport.extra_close)
            before = self.transport.extra_close
            if self.transport.observe(self.tick/HZ, width, requested, measured_force, loaded, 1/HZ):
                self.failure_reason = "Lost bilateral contact during transfer"
                self.grip_events.append(dict(bag=self.bag+1, event="contact_hold", phase=self.phase, tick=self.tick))
            if before == 0. and self.transport.extra_close > 0.:
                self.grip_events.append(dict(bag=self.bag+1, event="loaded_takeup", phase=self.phase, tick=self.tick))
        if self.contact_points:
            centers, rotations = self.packets[self.bag].state()
            for side, band, xyz, weight in self.contact_points:
                local = (np.asarray(xyz) - centers[band]) @ rotations[band]
                self.lift_contacts[self.bag][side].append((local[1], local[2] + CENTRES[band], weight))
            self.contact_points.clear()
        if capture:
            for obj in self.packets:
                obj.update_skin()
            # The rendering pipeline sees the settled physics step and its updated film together.
            self.world.render()
            self.world.render()
        self.tick += 1
        if self.tick % 4 == 0:
            poses = [obj.get_world_pose() for obj in self.packets]
            self.trace.append(
                [
                    self.tick,
                    self.bag,
                    self.phase,
                    self.robot.get_joint_positions()[self.ri].tolist(),
                    [np.r_[p, q].tolist() for p, q in poses],
                    self.robot.get_joint_positions()[self.grip].tolist(),
                ]
            )
        if capture:
            view = self.top if self.phase == "inspect_row_from_above" else self.over
            eye = cv2.cvtColor(view.get_rgba()[:, :, :3], cv2.COLOR_RGB2BGR)
            close = cv2.resize(
                cv2.cvtColor(self.side.get_rgba()[:, :, :3], cv2.COLOR_RGB2BGR),
                (400, 225),
            )
            strip = np.full((512, 400, 3), (25, 25, 25), dtype=np.uint8)
            chest = cv2.resize(
                cv2.cvtColor(self.chest.get_rgba()[:, :, :3], cv2.COLOR_RGB2BGR),
                (400, 225),
            )
            strip[28:253] = close
            strip[284:509] = chest
            cv2.putText(
                strip,
                "Fixed left D415",
                (10, 20),
                0,
                0.54,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                strip, "Chest D415", (10, 277), 0, 0.54, (240, 240, 240), 1, cv2.LINE_AA
            )
            cv2.rectangle(eye, (0, 0), (800, 35), (29, 31, 33), -1)
            title = f"OpenArm  |  Bag {min(self.bag + 1, 3)}/3  |  {self.phase.replace('_', ' ')}"
            cv2.putText(eye, title, (13, 24), 0, 0.64, (242, 242, 242), 1, cv2.LINE_AA)
            cv2.putText(
                eye,
                f"Isaac Sim 4.5   {self.tick / HZ:4.1f} s",
                (555, 23),
                0,
                0.55,
                (212, 220, 226),
                1,
                cv2.LINE_AA,
            )
            self.film.write(np.hstack([eye, strip]))

    def hold(self, dt):
        for _ in range(round(dt * HZ)):
            self.step()

    def run(self):
        self.failure_reason = None
        for i, d in enumerate(self.dest):
            self.bag = i
            self.transport = TransportFeedback()
            self.bilateral_streak = 0
            self.touched = {}
            if i:
                self.phase = "wait_for_refill"
                self.hold(0.8)
                centers = [x.get_world_pose()[0] for x in self.packets[:i]]
                tcp = self.arm.fk(self.robot.get_joint_positions()[self.ri])[:3, 3]
                previous_pts, previous_rot = self.packets[i - 1].state()
                previous_pose = posture(previous_pts, previous_rot)
                if not (
                    abs(previous_pose["face_yaw_deg"])
                    <= self.limits["maximum_face_yaw_error_deg"]
                    and -1.0
                    <= previous_pose["backward_lean_deg"]
                    <= self.limits["maximum_backward_lean_deg"]
                    and abs(previous_pose["side_tilt_deg"])
                    <= self.limits["maximum_side_tilt_deg"]
                ):
                    self.failure_reason = (
                        "Previous packet did not settle square against its support"
                    )
                    break
                if not receiving_clear(tcp, self.src[i].centre, centers):
                    self.failure_reason = (
                        "Previous packet or tool still at the receiving surface"
                    )
                    break
                self.packets[i].rest_on_edge(self.src[i], SOURCE_Z, *self.feed_edge)
                self.supply_events.append(
                    dict(
                        bag=i + 1,
                        tick=self.tick,
                        source="operator refill after prior packet and tool cleared receiving table",
                        clearance_m=float(
                            min(
                                np.linalg.norm(c[:2] - self.src[i].centre[:2])
                                for c in [tcp, *centers]
                            )
                        ),
                    )
                )
                self.hold(0.65)
            slot = observed_slot(
                d, [packet.get_world_pose()[0] for packet in self.packets[:i]]
            )
            self.supply_events[-1]["commanded_slot_y_m"] = float(slot.centre[1])
            pts, rot = self.packets[i].state()
            observed = Target(pts.mean(axis=0), rot[len(rot) // 2])
            outline = self.packets[i].asset.boundary(pts, rot)
            source_ok = (
                abs(observed.rotation[2, 2]) < 0.12
                and observed.rotation[0, 0] > 0.91
                and abs(outline[:, 2].min() - SOURCE_Z) < 0.002
                and (pts[:, 2].mean() - SOURCE_Z) > 0.048
            )
            self.supply_events[-1].update(
                settled_center_m=observed.centre.tolist(),
                settled_long_axis=observed.rotation[:, 2].tolist(),
                settled_face_normal=observed.rotation[:, 0].tolist(),
                long_edge_on_table=bool(source_ok),
            )
            if not source_ok:
                self.failure_reason = "Presented packet did not settle on its long edge against the feeder"
                break

            if self.video:
                self.shadow_captures.append(
                    dict(
                        frame="openarm_body_link0",
                        packet=i + 1,
                        right_q_rad=self.q[self.ri].tolist(),
                        feed_center_m=observed.centre.tolist(),
                        feed_rotation=observed.rotation.tolist(),
                        previous_centers_m=[
                            packet.get_world_pose()[0].tolist()
                            for packet in self.packets[:i]
                        ],
                        fixture={
                            key: self.fixture[key]
                            for key in ("pickup_center_m", "deck_z_m", "board_x_m")
                        },
                        motion_policy=args.motion_policy, shelf_observations=[],
                    )
                )

            def surface(phase_name):
                body = self.packets[i]
                centers, rotations = body.state()
                shell = body.asset.boundary(centers, rotations)
                if i == 0:
                    normal = np.array([1.0, 0.0, 0.0])
                    offset = self.fixture["board_x_m"]
                else:
                    previous = self.packets[i - 1]
                    bp, br = previous.state()
                    normal = br[len(br) // 2, :, 0]
                    boundary = previous.asset.boundary(bp, br)
                    offset = float(np.quantile(boundary @ normal, 0.04))
                if self.video:
                    self.shadow_captures[-1]["shelf_observations"].append(
                        dict(
                            phase=phase_name,
                            film_outline_m=shell.tolist(),
                            film_center_m=centers.mean(axis=0).tolist(),
                            film_rotation=rotations[len(rotations) // 2].tolist(),
                            rear_normal=normal.tolist(),
                            rear_plane_offset_m=offset,
                        )
                    )
                return (
                    shell,
                    centers.mean(axis=0),
                    rotations[len(rotations) // 2],
                    normal,
                    offset,
                    self.fixture["deck_z_m"],
                    self.fixture["board_x_m"],
                )

            for name, path, g, duration in phases(
                self.policy,
                self.arm,
                self.q[self.ri].copy(),
                observed,
                slot,
                i,
                surface,
                self.release_model, measured_carry=args.motion_policy != "recorded", centered=args.motion_policy in ("centered","seam"), seam_retreat=args.motion_policy=="seam",
            ):
                self.phase = name
                self.phase_start = self.tick
                self.phase_contacts = {}
                start = float(self.q[self.grip[0]])
                command = reference(path)
                tracking = TrackingProgress()
                if name == "withdraw":
                    # The native player visits the same compacted joint knots and
                    # enforces the measured robot's travel, acceleration and jerk limits.
                    knots = compact(path)
                    retreat = Profile([*knots[0], g], [[*q, g] for q in knots[1:]],
                                      arm_rate=taught_arm_rate("withdraw_from_shelf"))
                    duration = retreat.duration
                    command = lambda u: retreat.curve(u * retreat.duration)[:-1]
                if name == "open" and self.adaptive:
                    start = max(.0002, start - self.transport.extra_close)
                    desired = self.arm.fk(self.q[self.ri])
                    for attempt in range(1 + HZ):
                        tip = self.arm.fk(self.robot.get_joint_positions()[self.ri])
                        distance = float(np.linalg.norm(tip[:3, 3] - desired[:3, 3]))
                        angle = float(Rotation.from_matrix(tip[:3, :3] @ desired[:3, :3].T).magnitude())
                        if distance <= .004 and angle <= .03491:
                            break
                        if attempt < HZ:
                            self.q[self.grip] = start
                            self.step()
                    else:
                        self.failure_reason = "Tool has not reached the registered shelf pose"
                        break
                    self.grip_events.append(dict(bag=i+1, event="release_at_shelf", tick=self.tick,
                                                 tool_error_m=distance, tool_error_rad=angle))
                if name == "open":
                    # Peak derivative of the zero-end-velocity finger quintic is 1.875.
                    duration = max(duration, 1.875 * abs(g - start) / FINGER_SPEED)
                for k in range(1, round(HZ * duration) + 1):
                    u = k / round(HZ * duration)
                    self.q[self.ri] = command(u)
                    self.q[self.grip] = start + (g - start) * smooth(u)
                    self.step()
                    if self.failure_reason:
                        break
                    if self.adaptive and name in ("lift", "carry", "align", "seat", "press") and k % 4 == 0:
                        lag = float(np.max(np.abs(self.robot.get_joint_positions()[self.ri] - self.q[self.ri])))
                        self.transport.peak_lag = max(self.transport.peak_lag, lag)
                        if tracking.lagging(self.tick/HZ, self.robot.get_joint_positions()[self.ri], self.q[self.ri]):
                            self.transport.catchups += 1
                            for _ in range(round(1.5 * HZ)):
                                self.step()
                                error = np.max(np.abs(self.robot.get_joint_positions()[self.ri] - self.q[self.ri]))
                                if error <= .050 or self.failure_reason:
                                    break
                            if error > .050 and self.failure_reason is None:
                                self.failure_reason = "Joint tracking remained outside the recovery band"
                            if self.failure_reason:
                                break
                if self.failure_reason:
                    break
                if name in ("open", "withdraw"):
                    self.hold(1.0 if name == "open" else .80)
                if name == "close" and self.adaptive:
                    if self.bilateral_streak < self.limits["minimum_bilateral_contact_ticks"]:
                        self.failure_reason = "Pickup has no measured bilateral contact"
                        self.grip_events.append(dict(bag=i+1, event="pickup_hold", tick=self.tick))
                        break
                if name == "open" and self.adaptive:
                    jaws = self.robot.get_joint_positions()[self.grip]
                    if max(abs(jaws - g)) > .0017:
                        self.failure_reason = "Measured shelf opening did not converge"
                        break
                    self.grip_events.append(dict(bag=i+1, event="opening_verified", tick=self.tick,
                                                 measured_m=jaws.tolist(), target_m=g))
                pos, ori = self.packets[i].get_world_pose()
                points, rot = self.packets[i].state()
                skin = self.packets[i].asset.boundary(points, rot)
                bands = np.rad2deg(
                    Rotation.from_matrix(
                        np.swapaxes(rot[:-1], 1, 2) @ rot[1:]
                    ).magnitude()
                )
                self.maximum_bend[i] = max(self.maximum_bend[i], float(np.max(bands)))
                row = dict(
                    bag=i + 1,
                    phase=name,
                    bottom_m=round(float(skin[:, 2].min()), 4),
                    ends_m=np.round(points[[0, -1]], 4).tolist(),
                    fold_deg=np.round(bands, 1).tolist(),
                    tool_from_film=(self.arm.fk(self.robot.get_joint_positions()[self.ri])[:3,:3].T @ rot[len(rot)//2]).round(6).tolist(),
                    tcp_rotation=self.arm.fk(self.robot.get_joint_positions()[self.ri])[:3,:3].round(6).tolist(),
                    packet_m=np.round(pos, 4).tolist(),
                    finger_mm=np.round(
                        self.robot.get_joint_positions()[self.grip] * 1000, 2
                    ).tolist(),
                    tip_m=np.round(
                        self.arm.fk(self.robot.get_joint_positions()[self.ri])[:3, 3], 4
                    ).tolist(),
                    dual_contacts=self.bilateral.get(i, 0),
                    contacts=dict(self.phase_contacts),
                    catchups=self.transport.catchups,
                    reference_normal_force_n=self.transport.initial_load_n,
                    filtered_normal_force_n=self.transport.load_n,
                    max_tracking_error_rad=self.transport.peak_lag,
                    takeup_per_finger_m=self.transport.extra_close,
                )
                print(
                    f"seed {self.seed}  packet {i + 1}/3  {name:24}  centre {np.round(pos, 3).tolist()} m",
                    flush=True,
                )
                self.log.append(row)
                if name == "lift" and (
                    pos[2] - observed.centre[2] < self.limits["minimum_lift_m"]
                    or self.bilateral.get(i, 0)
                    < self.limits["minimum_bilateral_contact_ticks"]
                ):
                    self.failure_reason = (
                        "Bilateral lift was not observed at the receiving table"
                    )
                    break
            if self.failure_reason:
                break
        if self.failure_reason and self.adaptive:
            self.q = self.robot.get_joint_positions().copy()
        self.phase = "hold_at_failure" if self.failure_reason else "return_to_start"
        paths = [] if self.failure_reason and self.adaptive else home_paths(self.policy, self.arm, self.q[self.ri].copy())
        for path in paths:
            home = reference(path)
            for k in range(1, round(2.5 * HZ) + 1):
                self.q[self.ri] = home(k / (2.5 * HZ))
                self.step()
        self.phase = "inspect_row_from_above"
        self.hold(2.5)
        self.audit_start = self.tick
        self.hold(1.0)
        audits = []
        for i, (obj, d) in enumerate(zip(self.packets, self.dest)):
            p, _ = obj.get_world_pose()
            selected = [
                log
                for log in self.log
                if log["bag"] == i + 1 and log["phase"] == "lift"
            ]
            lifting = (
                selected[0]["packet_m"][2] - self.src[i].centre[2] if selected else 0.0
            )
            last = [row[4][i][:3] for row in self.trace[-30:]]
            drift = float(np.linalg.norm(np.ptp(last, axis=0)))
            points, rot = obj.state()
            angles = posture(points, rot)
            bottom = float(obj.asset.boundary(points, rot)[:, 2].min())
            support = {name: len(ticks) for name, ticks in self.support[i].items()}
            window_ticks = HZ // self.limits["support_windows_in_final_second"]
            windows = {
                k: len({(tick - self.audit_start) // window_ticks for tick in ticks})
                for k, ticks in self.support[i].items()
            }
            force = self.support_impulse[i]
            count = self.bilateral.get(i, 0)
            tests = placement(
                self.limits,
                p,
                angles,
                bottom,
                self.fixture["deck_z_m"],
                d.centre[1],
                lifting,
                count,
                drift,
                windows,
                force,
            )
            grip_location = {}
            for side, samples in self.lift_contacts[i].items():
                if samples:
                    values = np.asarray(samples)
                    y, z = np.average(values[:, :2], axis=0, weights=values[:, 2])
                    grip_location[side] = dict(height_from_upright_bottom_m=float(z + .084),
                                               nearest_side_edge_m=float(.059 - abs(y)))
            tests["filled_lower_grip"] = len(grip_location) == 2 and all(
                self.limits["min_grip_height_m"] <= sample["height_from_upright_bottom_m"] <= self.limits["max_grip_height_m"]
                and sample["nearest_side_edge_m"] >= self.limits["min_grip_side_inset_m"]
                for sample in grip_location.values())
            audits.append(
                dict(
                    bag=i + 1,
                    center_m=p.tolist(),
                    lift_m=float(lifting),
                    bottom_m=bottom,
                    rest_drift_m=drift,
                    bilateral_ticks=count,
                    support_ticks=support,
                    support_windows=windows,
                    reported_support_impulse_ns=force,
                    **angles,
                    grip_contact=grip_location,
                    observed_fold_max_deg=float(self.maximum_bend[i]),
                    checks={k: bool(v) for k, v in tests.items()},
                    passed=all(tests.values()),
                )
            )
        xs, ys = np.array([a["center_m"][:2] for a in audits]).T
        row_ok = bool(
            np.ptp(ys) <= self.limits["maximum_row_y_spread_m"]
            and np.all(-np.diff(xs) >= self.limits["minimum_depth_spacing_m"])
        )
        unrelated = sorted(self.wrong_contacts)
        arm_contacts = [
            pair
            for pair in self.contacts
            if "/OpenArm/" in pair and "/Pouch" not in pair
        ]
        return_error = float(
            np.max(
                np.abs(self.robot.get_joint_positions()[self.ri] - self.policy.start_q)
            )
        )
        self.close()
        (args.out / f"seed-{self.seed}-trace.json").write_text(json.dumps(self.trace))
        if self.video:
            with gzip.open(
                args.out / f"seed-{self.seed}-observations.json.gz",
                "wt",
                encoding="utf-8",
            ) as file:
                json.dump(self.shadow_captures, file, allow_nan=False)
        report = dict(
            inputs=fingerprints,
            motion_policy=args.motion_policy, grip_policy=args.grip_policy, condition=args.condition, grip_events=self.grip_events,
            disturbances=sorted(self.disturbance_observed),
            seed=self.seed,
            parameters=self.parameters,
            supply_events=self.supply_events,
            bag_results=audits,
            row_order_and_spread_passed=row_ok,
            row_y_spread_m=float(np.ptp(ys)),
            failure_reason=self.failure_reason,
            passed=bool(
                len(self.supply_events) == 3
                and self.failure_reason is None
                and all(e["long_edge_on_table"] for e in self.supply_events)
                and row_ok
                and all(a["passed"] for a in audits)
                and not unrelated
                and not arm_contacts
                and return_error < self.limits["maximum_return_joint_error_rad"]
            ),
            return_joint_max_error_rad=return_error,
            unexpected_packet_contacts=unrelated,
            arm_fixture_or_self_contacts=arm_contacts,
            phases=self.log,
            contact_pairs=self.contacts,
        )
        (args.out / f"seed-{self.seed}.json").write_text(json.dumps(report, indent=2))
        print(
            "RESULT",
            self.seed,
            report["passed"],
            [a["checks"] for a in audits],
            flush=True,
        )

    def close(self):
        if self.film is not None:
            self.film.release()
        self.sub = None


def main():
    from isaacsim.core.utils.stage import create_new_stage

    args.out.mkdir(parents=True, exist_ok=True)
    settings = carb.settings.get_settings()
    settings.set_int("/rtx/post/aa/op", 0)
    settings.set_bool("/rtx/post/motionblur/enabled", False)
    for index, seed in enumerate(args.seeds):
        if index:
            World.clear_instance()
            create_new_stage()
            simulation_app.update()
        world = World(stage_units_in_meters=1.0, physics_dt=1 / HZ, rendering_dt=1 / HZ)
        trial = Trial(world, seed, args.video and index == 0)
        try:
            trial.run()
        except ValueError as exc:
            trial.close()
            (args.out / f"seed-{seed}.json").write_text(
                json.dumps(
                    dict(
                        seed=seed,
                        inputs=fingerprints,
                        passed=False, motion_policy=args.motion_policy, grip_policy=args.grip_policy, condition=args.condition,
                        disturbances=sorted(trial.disturbance_observed), grip_events=trial.grip_events,
                        failure_reason=str(exc),
                        phases=trial.log,
                        supply_events=trial.supply_events,
                        bag_results=[],
                    ),
                    indent=2,
                )
            )
            print("FAILED", seed, str(exc), flush=True)


try:
    main()
finally:
    simulation_app.close()
