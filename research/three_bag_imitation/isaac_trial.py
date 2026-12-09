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
p.add_argument("--chunk-policy", choices=("rbf","act"))
p.add_argument("--continuous-carry", action="store_true", help="Test a through-velocity simulation clock for the three loaded carry chunks")
p.add_argument("--contact-refinement", action="store_true", help="Enable calibrated per-pad load refinement on the first loaded chunk")
p.add_argument("--verify-transfer", action="store_true", help="Verify stationary bilateral grip and fresh views after liftoff, then replan the carry")
p.add_argument("--geometry-dir", type=Path)
p.add_argument("--visual-servo", action="store_true", help="Use the registered hand-feed pose, then track the gripped pouch with RGB-D")
p.add_argument("--save-visual-frames", action="store_true", help="Archive registered camera observations and pose priors in the trial output")
p.add_argument("--planner-dir", type=Path)
p.add_argument("--empty-scene-physics", action="store_true", help="Study only: use a human-free simulated scene for the controller ablation")
p.add_argument("--visitor", choices=("withdraw","entry_withdraw","persistent","depth_gap"))
p.add_argument("--depth-backdrop", action="store_true", help="Add a distant matte background to the simulated camera layout")
p.add_argument("--effort-probe", action="store_true", help="Record projected jaw efforts through the first pickup and release")
p.add_argument("--sensor-probe", action="store_true", help="Capture a policy RGB-D observation then exit")
p.add_argument("--standing-probe", action="store_true", help="Compare a small nudge and a toppling impulse on a freely standing shelved bag")
p.add_argument("--visual-pose-bench", action="store_true", help="Render controlled in-grip offsets at identical encoder positions")

p.add_argument("--motion-policy", choices=("recorded","measured","centered","seam","supported","indexed"), default="recorded")
p.add_argument("--condition", choices=("nominal", "compliance", "lag", "combined", "drop", "miss"), default="nominal")
p.add_argument("--grip-policy", choices=("adaptive", "reference"), default="adaptive")
args = p.parse_args()
if args.visual_servo and not (args.chunk_policy and args.planner_dir and args.motion_policy in ("seam", "supported", "indexed")):
    p.error("Visual placement needs a multimodal policy, MoveIt, and a seam-aware motion policy")
if args.verify_transfer and (args.empty_scene_physics or not args.planner_dir or not args.chunk_policy):
    p.error("Transfer verification needs the active RGB-D guard, learned policy and MoveIt")
if args.empty_scene_physics and (args.visitor or not args.planner_dir or not args.chunk_policy):
    p.error("Empty-scene ablation requires learned chunks and MoveIt in an Isaac scene with no visitor")
if args.visitor and not args.planner_dir:
    p.error("Visitor challenge requires the planning service and dual-camera watcher")
if args.continuous_carry and not (args.chunk_policy and args.planner_dir):
    p.error("Continuous carry requires the learned trajectory and the planning service")
if args.contact_refinement and not args.chunk_policy:
    p.error("Contact refinement needs a learned policy")
if args.chunk_policy and not args.geometry_dir:
    p.error("A chunk policy needs an active temporal MASt3R exchange")
if args.visual_pose_bench and not args.geometry_dir:
    p.error("The pose benchmark needs the temporal MASt3R exchange")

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
if args.chunk_policy:
    for label, file in {
        "chunk_policy_code_sha256": Path(__file__).with_name("multimodal_policy.py"),
        "chunk_projection_sha256": Path(__file__).with_name("study_control.py"),
        "multimodal_rbf_sha256": args.model.parent/"multimodal-rbf.npz",
        **({"multimodal_act_sha256":args.model.parent/"multimodal-act.npz"} if args.chunk_policy=="act" else {}),
        **({"contact_calibration_sha256":args.model.parent/"contact-head.json"} if args.contact_refinement else {})
    }.items():
        fingerprints[label] = hashlib.sha256(file.read_bytes()).hexdigest()
if args.visual_servo:
    for filename in ("visual_pouch.py","visual_release.py","jaw-clearance.json","study_temporal.py","shelf_stability.py","cod_snack_reference.jpg"):
        fingerprints[filename + "_sha256"] = hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
if args.visual_servo:
    hull_meta = json.loads(Path(__file__).with_name("jaw-clearance.json").read_text())
    if hull_meta["urdf_sha256"] != fingerprints["urdf_sha256"]:
        p.error("Measured jaw envelope belongs to a different V10 URDF")
from shelf_stability import StandingAudit, contact_outcome, previous_contact, supported_shelf_pose, supporting_pouch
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
        self.watch = self.visitor = None
        self.visitor_contacts = set()
        self.hand_trace = []
        self.first_carry_tick = None
        self.withdrawal_events = []
        self.last_gripper = None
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
        self.previous_contacts = set()
        self.pouch_support_contacts = set()
        self.standing = None
        self.bilateral = {}
        self.shadow_captures = []
        self.lift_contacts = [dict(left=[], right=[]) for _ in range(3)]
        self.contact_points = []
        self.transport = TransportFeedback()
        self.geometry = self.predictor = self.planner = None
        self.query_log = []
        self.camera_poses = []
        self.fully_observed_welds = False
        self.observed_side_welds = False
        self.recent_welds = False
        self.on_shelf = []
        self.shelf_handoffs = []
        self.last_film = self.tool_from_film = None
        self.film_measured_in_grip = False
        self.carry_pose_uncertain = False
        self.film_observer = None
        if args.visual_servo:
            from visual_pouch import FilmObserver
            self.film_observer = FilmObserver()
        self.planning_log = []
        self.gripper_effort_samples = []
        self.history = None
        if args.chunk_policy:
            from multimodal_policy import Predictor
            from study_control import GeometryExchange
            self.predictor = Predictor(args.model.parent, args.chunk_policy)
            self.geometry = GeometryExchange(args.geometry_dir)
        if args.planner_dir:
            from stocking_planner import MoveItSession
            self.planner = MoveItSession(args.planner_dir)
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
        if self.film_observer:
            self.standing = StandingAudit(self.fixture,HZ)
        self.src, self.dest = targets(self.fixture, offsets)
        self.nominal, _ = targets(self.fixture, np.zeros((3, 3)))
        if self.film_observer:
            # Study the interval after one operator-registered handoff. The
            # pouch still settles freely and its material/contacts vary by seed.
            self.src = self.nominal
            feed_record = json.loads((grip_dir/"taught-route.json").read_text())["packets"][0]
            self.feed_mark = Target(np.asarray(feed_record["feed_center_m"]),
                                    np.asarray(feed_record["feed_rotation"]))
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
        if args.depth_backdrop:
            # Positive depth behind the hand is needed to distinguish withdrawal
            # from an occluded gesture. The panels have no contact geometry.
            from isaacsim.core.api.objects import VisualCuboid
            for name, center, scale in (("FarDepthPanel",[.98,.0,.22],[.02,2.0,1.5]),
                                        ("SideDepthPanel",[.18,-.83,.22],[1.8,.02,1.5])):
                world.scene.add(VisualCuboid("/World/"+name,name=name,position=color(center),
                                             scale=color(scale),size=1.,color=color([.49,.52,.57])))
        if args.visitor in ("withdraw","entry_withdraw","persistent"):
            from visitor import Visitor
            self.visitor = Visitor(stage,args.out,args.visitor,HZ)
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
        if self.video or args.chunk_policy or args.sensor_probe or args.planner_dir or args.visual_pose_bench:
            for c in ((self.over,self.side,self.chest,self.top) if self.video else (self.side,self.chest)):
                c.initialize()
            if args.chunk_policy or args.sensor_probe or args.planner_dir or args.visual_pose_bench:
                for cam in (self.chest,self.side):
                    cam.add_distance_to_image_plane_to_frame()
                import omni.replicator.core as rep
                self.axial_depth = {}
                for cam in (self.chest, self.side):
                    annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
                    annotator.attach([cam.get_render_product_path()])
                    self.axial_depth[cam.prim_path] = annotator
            for _ in range(12):
                world.render()
        if self.video:
            self.film = cv2.VideoWriter(
                str(args.out / f"seed-{seed}-raw.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                15,
                (1200, 512),
            )
            if not self.film.isOpened():
                raise RuntimeError("Video writer failed")
        if args.planner_dir and not args.empty_scene_physics:
            from stocking_watch import Watch
            self.watch = Watch(args.planner_dir,HZ,allow_residual_plan=args.visual_servo)
        self.hold(0.7)
        if self.video:
            stage.GetRootLayer().Export(str(args.out / "three-bag.usda"))

    def observe_cameras(self, *, settle_render=False):
        if settle_render:
            # A stationary authored point array can leave the preceding mesh in
            # one RTX vertex buffer. Refresh both buffers of the visible skin
            # around the exact pose; the colliders and simulation time stand still.
            for obj in self.packets:
                centers, rotations = obj.state()
                obj.asset.update_visual(centers+[0.,0.,1.e-6], rotations)
            self.world.render()
        for obj in self.packets:
            obj.update_skin()
        return self.read_cameras(settle_render=settle_render)

    def read_cameras(self, *, settle_render=False):
        # Fetch both channels from one completed sensor frame. In Kit 4.5
        # raw annotator RGB and the camera's cached depth can be one capture
        # apart after a change of the deforming mesh.
        for _ in range(6 if settle_render else 2):
            self.world.render()
        def read(cam):
            rgba = cam.get_rgba()
            axial = self.axial_depth[cam.prim_path].get_data()
            if rgba is None or axial is None or rgba.ndim!=3:
                raise RuntimeError("Waiting for first rendered RGB-D pair")
            rgb = rgba[:,:,:3].copy()
            depth = axial.copy()
            if rgb.shape != (360,640,3) or rgb.std() < 1 or depth.shape != rgb.shape[:2]:
                raise RuntimeError("Invalid RGB-D frame from the research camera")
            depth = np.where(np.isfinite(depth) & (depth > 0) & (depth <= 5.),depth,0.)
            if np.count_nonzero(depth) < 128:
                raise RuntimeError("No optical-axis depth from research camera")
            return rgb,depth,cam.get_intrinsics_matrix()
        chest,cz,ck = read(self.chest)
        left,lz,lk = read(self.side)
        stamp = self.tick/HZ
        if self.predictor and (not self.history or self.history[-1][1] < stamp):
            self.history = (self.history or [])[-15:]+[(chest,stamp)]
        return dict(chest_rgb=chest,left_rgb=left,chest_depth_m=cz,left_depth_m=lz,
                    chest_K=ck,left_K=lk,
                    base_from_chest=np.array(self.fixture["chest_base_from_optical"]),
                    base_from_left=np.array(self.fixture["left_base_from_optical"]),
                    tick=self.tick,time_s=self.tick/HZ,seed=self.seed)

    def condition_chunk(self, path, phase, progress, held, remaining_seconds, clock="quintic"):
        measured = self.robot.get_joint_positions()
        right = np.r_[measured[self.ri], measured[self.grip].mean()]
        planned = np.asarray(path).copy()
        planned[0] = right[:7]
        if self.predictor:
            from study_control import predict_knots
            view = self.observe_cameras(settle_render=bool(self.film_observer and phase == "carry"))
            history = [(im,t) for im,t in self.history or [] if .08 <= view["time_s"]-t <= 1.]
            if not history:
                raise RuntimeError("Missing causal previous chest frame")
            view["previous_chest_rgb"],view["previous_time_s"] = history[-1]
            if self.film_observer and phase == "carry":
                from visual_pouch import PouchPose, UnseenPouch, carry_update_consistent, full_welds, lateral_welds, pose_error
                grid, cloud = self.geometry.predict(view, pouch_cloud=True)
                tip = self.arm.fk(right[:7])
                prior = PouchPose.from_matrix(tip @ self.tool_from_film)
                pad_load = HZ * min(self.finger_impulses.get(side,0.) for side in ("left","right"))
                self.recent_welds = False
                try:
                    film, evidence = self.film_observer.measure(view,prior,cloud)
                    if not carry_update_consistent(evidence):
                        self.carry_pose_uncertain = True
                        raise UnseenPouch("Large apparent slip from an uncorroborated reverse face")
                except UnseenPouch as exc:
                    self.fully_observed_welds = False
                    self.observed_side_welds = False
                    self.recent_welds = (not self.carry_pose_uncertain and self.held_welds.available(
                        self.tick/HZ, right[-1], pad_load, self.bilateral_streak/HZ))
                    self.camera_poses.append(dict(tick=self.tick,bag=self.bag+1,phase="carry_update",usable=False,
                                                  retained_side_width=self.recent_welds,reason=str(exc)))
                else:
                    # Score against the simulated body only after selecting the sensor estimate.
                    centers, rotations = self.packets[self.bag].state()
                    error, angle = pose_error(film, PouchPose(centers.mean(axis=0),rotations[len(rotations)//2]))
                    self.camera_poses.append(dict(tick=self.tick,bag=self.bag+1,phase="carry_update",usable=True,
                                                  audit_center_error_mm=1000*error,audit_angle_error_deg=angle,**evidence))
                    self.carry_pose_uncertain = False
                    self.fully_observed_welds = full_welds(evidence)
                    self.observed_side_welds = lateral_welds(evidence)
                    self.held_welds.observe(self.tick/HZ, evidence, right[-1], pad_load)
                    self.last_film = film
                    self.tool_from_film = np.linalg.solve(tip,film.matrix())
                    self.film_measured_in_grip = True
            else:
                grid = self.geometry.predict(view)
            pair = np.asarray(self.robot.get_measured_joint_efforts(joint_indices=np.asarray(self.grip)))
            # Both slider coordinates increase on opening. Their work-conjugate
            # force for common finger displacement is F_left + F_right (N).
            finger_effort = float(pair.sum()) if pair.shape == (2,) and np.isfinite(pair).all() else np.nan
            effort = np.r_[self.robot.get_measured_joint_efforts(joint_indices=np.asarray(self.ri)), finger_effort]
            contact = None
            if args.contact_refinement and phase=="carry" and progress==0 and self.transport.lift_loads:
                reference_n = float(np.median(self.transport.lift_loads))
                contact = dict(phase_name="lift",jaws_m=measured[self.grip],reference_n=reference_n,
                               filtered_n=reference_n)
            planned, entry = predict_knots(self.predictor,view,grid,right,effort,
                                            planned,phase,progress,self.arm,
                                            remaining_seconds=remaining_seconds,contact=contact,clock=clock)
            self.query_log.append(dict(**entry,tick=self.tick,bag=self.bag+1,phase=phase,
                                  phase_fraction=progress,policy=args.chunk_policy,
                                  prior_rgb_age_s=view["time_s"]-view["previous_time_s"],
                                  jaw_axis_forces_n=pair.tolist(),
                                  common_opening_force_n=(finger_effort if np.isfinite(finger_effort) else None),
                                  camera_mean_rgb=[float(view[k].mean()) for k in ("chest_rgb","left_rgb")],
                                  camera_depth_fraction=[float(np.mean(view[k]>0)) for k in ("chest_depth_m","left_depth_m")],
                                  normal_force_n=[HZ*self.finger_impulses.get(side,0.) for side in ("left","right")]))
        through = clock in ("cruise", "exit")
        if through:
            # The servo follows the last issued target with a finite phase lag.
            # Validate the encoder-to-command span and the continued task path
            # together. Jumping the issued setpoint backwards to the encoder
            # every time a sensor chunk starts creates an artificial impulse.
            through_target = self.q[self.ri].copy()
            advance = through_target-right[:7]
            if np.max(abs(advance)) > .05:
                raise RuntimeError("A through-velocity join exceeds the tracking envelope")
            ahead = np.flatnonzero((planned[1:]-through_target) @ advance >= 0)
            next_knot = 1+int(ahead[0]) if len(ahead) else len(planned)-1
            planned = np.vstack([right[:7],through_target,planned[next_knot:]])
        if self.planner and (phase=="carry" or (phase=="return" and self.film_observer)):
            residual = sorted(self.watch.residual_boxes) if phase=="carry" and self.watch and self.watch.can_plan_around_unknown() else []
            bounds = self.watch.bounds if self.watch and not residual else None
            if phase=="return":
                held = np.eye(4)
            elif self.film_observer and self.tool_from_film is not None:
                held = self.tool_from_film
            planned = np.asarray(self.planner.plan(right[:7],planned,measured[self.li],float(right[-1]),
                                 self.bag+1,held,clear=(self.watch.clear or bool(residual)) if self.watch else args.empty_scene_physics,
                                 last_hand_bounds=bounds,unresolved_boxes=residual,
                                 uncertain_payload=bool(self.film_observer and (not self.film_measured_in_grip or self.carry_pose_uncertain)),
                                 measured_film=bool(self.film_observer and self.film_measured_in_grip),
                                 full_welds=bool(self.fully_observed_welds), lateral_welds=self.observed_side_welds, recent_welds=self.recent_welds, empty_grip=(phase=="return"),
                                 left_finger=float(measured[self.lgrip].mean())))
            if residual:
                self.watch.checked_boxes = frozenset(residual)
            self.planning_log.append(dict(tick=self.tick,bag=self.bag+1,phase=phase,unknown_boxes=len(residual),
                **{k:v for k,v in self.planner.last_result.items() if k!="path"}))
        if (planned.ndim != 2 or planned.shape[1] != 7 or len(planned)<2 or not np.isfinite(planned).all()
                or np.max(abs(planned[0]-right[:7]))>.002):
            raise ValueError("Invalid planned joint path")
        if through:
            matches = np.flatnonzero(np.max(abs(planned-through_target),axis=1)<1e-9)
            if not len(matches) or matches[-1] >= len(planned)-1:
                raise RuntimeError("Validated route requires a stationary replan at the chunk join")
            planned = planned[matches[-1]:]
        return planned

    def locate_film(self, prior, phase):
        from visual_pouch import UnseenPouch, pose_error, PouchPose
        # The D415 render products deliver at successive physics stamps. Let
        # fresh exposures arrive at the existing endpoint before registering
        # the print. No trajectory advances during these exposures.
        for _ in range(round(.12*HZ)):
            self.step()
        view = self.observe_cameras(settle_render=True)
        history = [(im,t) for im,t in self.history if .08 <= view["time_s"]-t <= 1.]
        if not history:
            raise UnseenPouch("No advancing chest frame for visual placement")
        view["previous_chest_rgb"], view["previous_time_s"] = history[-1]
        _, cloud = self.geometry.predict(view, pouch_cloud=True)
        entry = dict(tick=self.tick, bag=self.bag+1, phase=phase)
        if args.save_visual_frames:
            folder = args.out / ("vision-" + str(self.seed))
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f"{self.tick:07}-{phase}.npz", **view, prior=prior.matrix(), pouch_xyz_m=cloud)
        released_support = None
        if phase == "after_withdrawal":
            from visual_pouch import ReleasedSupport
            normal, plane = np.array([1.,0.,0.]), self.fixture["board_x_m"]
            if self.on_shelf:
                previous = self.on_shelf[-1]
                normal = previous.rotation[:,0]
                plane = float(np.quantile(previous.boundary() @ normal, .04))
            released_support = ReleasedSupport(self.fixture["deck_z_m"],normal,plane)
        try:
            film, evidence = self.film_observer.measure(view, prior, cloud, released_support=released_support)
        except UnseenPouch as exc:
            self.camera_poses.append(dict(**entry, usable=False, reason=str(exc)))
            raise
        # Ground truth is recorded only after estimation for independent scoring.
        centers, rotations = self.packets[self.bag].state()
        error, angle = pose_error(film,PouchPose(centers.mean(axis=0),rotations[len(rotations)//2]))
        self.camera_poses.append(dict(**entry, **evidence, usable=True, center_m=film.center.tolist(),
                                      rotation=film.rotation.tolist(), audit_center_error_mm=1000*error,
                                      audit_angle_error_deg=angle))
        from visual_pouch import full_welds, lateral_welds
        self.fully_observed_welds = full_welds(evidence)
        self.observed_side_welds = lateral_welds(evidence)
        self.recent_welds = False
        self.last_film = film
        return film

    def observe_from_free_space(self, phase_name):
        """Seek a view of the gripped film above the rack, on a checked short path."""
        from stocking_planner import MoveItRejected
        from visual_pouch import PouchPose, UnseenPouch
        if not self.film_measured_in_grip or self.bilateral_streak < self.limits["minimum_bilateral_contact_ticks"]:
            raise UnseenPouch("No verified held-film transform for a new viewpoint")
        origin = self.arm.fk(self.robot.get_joint_positions()[self.ri])
        previous_phase = self.phase
        self.phase = "inspect_held_pouch"
        try:
            for delta in ([0.,0.,-.025],[-.020,-.012,-.030]):
                measured = self.robot.get_joint_positions()
                q = measured[self.ri]
                target = origin[:3,3]+delta
                goal = self.arm.ik(target,origin[:3,:3],q)
                pose = self.arm.fk(goal)
                prior = PouchPose.from_matrix(pose @ self.tool_from_film)
                if (np.linalg.norm(pose[:3,3]-target)>.003 or max(abs(goal-q))>.24 or
                        prior.boundary()[:,2].min()<self.fixture["deck_z_m"]+.060):
                    continue
                self.await_clear()
                clear = self.watch.clear if self.watch else args.empty_scene_physics
                try:
                    self.planner.plan(q,[goal],measured[self.li],float(measured[self.grip].mean()),
                        self.bag+1,self.tool_from_film,clear=clear,measured_film=True,uncertain_payload=self.carry_pose_uncertain,
                        full_welds=self.fully_observed_welds,lateral_welds=self.observed_side_welds,left_finger=float(measured[self.lgrip].mean()),
                        last_hand_bounds=self.watch.bounds if self.watch else None)
                except MoveItRejected:
                    continue
                result = self.planner.last_result
                if result["method"] != "verified_policy":
                    continue
                self.planning_log.append(dict(tick=self.tick,bag=self.bag+1,phase=self.phase,
                                              method=result["method"],samples=result["samples"]))
                duration = max(.8,1.875*max(abs(goal-q))/.35)
                steps = int(np.ceil(HZ*duration))
                for k in range(1,steps+1):
                    self.q[self.ri] = q+(goal-q)*smooth(k/steps)
                    self.step()
                    if self.failure_reason or self.bilateral_streak==0:
                        raise UnseenPouch(self.failure_reason or "Lost grip while seeking a viewpoint")
                tip = self.arm.fk(self.robot.get_joint_positions()[self.ri])
                try:
                    return self.locate_film(PouchPose.from_matrix(tip@self.tool_from_film),phase_name+"_new_view")
                except UnseenPouch:
                    continue
            raise UnseenPouch("No verified free-space viewpoint resolved the gripped pouch")
        finally:
            self.phase = previous_phase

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
            if "/VisitorHand" in key and ("/OpenArm/" in key or "/Pouch" in key):
                self.visitor_contacts.add(key)
                if self.failure_reason is None:
                    self.failure_reason = "Simulated visitor contact, holding"
            if self.film_observer and "/OpenArm/" in key and "/Pouch" not in key and self.failure_reason is None:
                self.failure_reason = "Simulated arm contact, holding: " + key
            self.contacts[key] = self.contacts.get(key, 0) + 1
            self.phase_contacts[key] = self.phase_contacts.get(key, 0) + 1
            if (
                "/OpenArm/" in key
                and "/Pouch" in key
                and f"/Pouch{self.bag + 1}/" not in key
            ):
                record = (self.bag+1,self.phase,key)
                earlier = previous_contact(self.bag+1,key)
                if self.film_observer and earlier is not None and earlier <= len(self.on_shelf):
                    self.previous_contacts.add(record)
                else:
                    self.wrong_contacts.add(record)
                    if self.film_observer and self.failure_reason is None:
                        self.failure_reason = "Contact with a pouch outside the active stocking task"
            if self.film_observer and "/Pouch" in a and "/Pouch" in b:
                earlier = supporting_pouch(self.bag+1, key)
                if earlier is not None and earlier <= len(self.on_shelf):
                    self.pouch_support_contacts.add((self.bag+1,self.phase,earlier))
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

    def hand_observed_clear(self):
        if self.visitor:
            self.visitor.update(self.tick,self.bag,self.phase)
        if self.phase=="carry" and self.first_carry_tick is None:
            self.first_carry_tick = self.tick
        def frames():
            view = self.observe_cameras()
            if (args.visitor=="depth_gap" and self.bag==0 and self.phase=="carry" and
                    .3 <= (self.tick-self.first_carry_tick)/HZ < 1.8):
                view["left_depth_m"] = np.zeros_like(view["left_depth_m"])
            return view
        return self.watch.poll(self.tick,self.phase,frames)

    def await_clear(self):
        """Advance only the stationary plant during an interruption."""
        if self.watch is None or self.hand_observed_clear() or self.watch.checked_carry(self.phase):
            return False
        pending = self.q.copy()
        stopped = self.robot.get_joint_positions().copy()
        grip = pending[self.grip] if self.last_gripper is None else self.last_gripper
        self.q[self.ri],self.q[self.li],self.q[self.grip] = stopped[self.ri],stopped[self.li],grip
        start = self.tick
        event = dict(phase=self.phase,hold_from_tick=start,stationary_tick=None,
                     maximum_right_excursion_rad=0.,causes=list(self.watch.reason))
        self.withdrawal_events.append(event)
        while True:
            self.plant_step()
            arm_q = self.robot.get_joint_positions()[self.ri]
            event['maximum_right_excursion_rad'] = max(event['maximum_right_excursion_rad'],
                                                       float(np.max(abs(arm_q-stopped[self.ri]))))
            if (event['stationary_tick'] is None and
                    np.max(np.abs(self.robot.get_joint_velocities()[self.ri+self.li]))<=.045):
                event['stationary_tick'] = self.tick
            if self.visitor_contacts:
                raise RuntimeError('Visitor contact during hold')
            if ((self.hand_observed_clear() or (self.phase=="carry" and self.watch.can_plan_around_unknown())) and
                    np.max(np.abs(self.robot.get_joint_velocities()[self.ri+self.li]))<=.045):
                break
            if self.tick-start>=10*HZ:
                raise RuntimeError('Independent RGB-D guard holding: '+str(self.watch.reason))
        event["stationary_clear_tick"] = self.tick
        self.phase_start += self.tick-start
        if self.phase not in ('settle','carry','wait_for_refill','inspect_row_from_above'):
            raise RuntimeError('Hand cleared during a contact or unverified phase; holding current position')
        self.q[:] = pending
        return True

    def step(self):
        if self.await_clear() and self.phase=='carry':
            raise RuntimeError('Interrupted stationary transfer requires a new MoveIt plan')
        self.plant_step()
        if self.visitor_contacts:
            raise RuntimeError('Visitor contact in physics')

    def verify_loaded_transfer(self):
        """Hold measured joints and require steady pad contact and fresh views."""
        measured = self.robot.get_joint_positions()
        self.q[self.ri], self.q[self.li] = measured[self.ri], measured[self.li]
        start = self.tick
        samples = self.watch.samples
        settled = 0
        reference = float(np.median(self.transport.lift_loads)) if self.transport.lift_loads else 0.
        if not np.isfinite(reference) or reference <= 0.:
            raise RuntimeError('No measured bilateral load on lifting the pouch')
        while self.tick-start < 3*HZ:
            self.await_clear()
            self.plant_step()
            force = HZ*min(self.finger_impulses.get(side,0.) for side in ('left','right'))
            velocity = self.robot.get_joint_velocities()[self.ri+self.li]
            if self.failure_reason or self.visitor_contacts:
                raise RuntimeError(self.failure_reason or 'Visitor contact during transfer verification')
            settled = settled+1 if (np.max(abs(velocity)) <= .045 and
                                    .7*reference <= force <= 1.3*reference) else 0
            if settled >= HZ//2 and self.watch.samples-samples >= 4 and self.hand_observed_clear():
                self.grip_events.append(dict(bag=self.bag+1,event='verified_loaded_transfer',tick=self.tick,
                    hold_s=(self.tick-start)/HZ,stable_s=settled/HZ,pad_force_n=force,reference_n=reference,
                    fresh_observations=self.watch.samples-samples))
                self.phase_start += self.tick-start
                return
        raise RuntimeError('Loaded transfer did not settle within the simulated observation window')

    def finish_interrupted_carry(self, remaining, held, progress, remaining_seconds, event=None):
        # New plans start from encoders after both arms have stopped. Retain the
        # observed occupied region, and execute only the line segments MoveIt checked.
        from stocking_planner import MoveItRejected
        deadline = self.tick+10*HZ
        while True:
            record = self.withdrawal_events[-1] if event is None else event
            try:
                planned = self.condition_chunk(remaining,"carry",progress,held,remaining_seconds)
            except MoveItRejected as exc:
                if not self.watch or not self.watch.can_plan_around_unknown():
                    raise
                refused = self.watch.residual_boxes.copy()
                self.watch.checked_boxes = frozenset()
                stopped = self.robot.get_joint_positions()
                self.q[self.ri], self.q[self.li] = stopped[self.ri], stopped[self.li]
                record.setdefault("rejected_plans",[]).append(str(exc))
                while self.tick < deadline:
                    self.plant_step()
                    clear = self.hand_observed_clear()
                    if self.failure_reason or self.visitor_contacts:
                        raise RuntimeError(self.failure_reason or 'Visitor contact during hold')
                    changed = self.watch.can_plan_around_unknown() and self.watch.residual_boxes!=refused
                    if (clear or changed) and np.max(abs(self.robot.get_joint_velocities()[self.ri+self.li]))<=.045:
                        break
                else:
                    raise
                continue
            record.update(moveit_method=self.planner.last_result["method"],checked_states=self.planner.last_result["samples"])
            for a,b in zip(planned,planned[1:]):
                size = float(np.max(np.abs(b-a)))
                if size<1e-6:
                    continue
                seconds = max(.10,1.875*size/.55,np.sqrt(5.78*size/1.5),(60.*size/18.)**(1./3.))
                steps = max(1,int(np.ceil(HZ*seconds)))
                for k in range(1,steps+1):
                    if self.await_clear():
                        break
                    self.q[self.ri] = a+(b-a)*smooth(k/steps)
                    self.step()
                    if self.failure_reason:
                        return
                else:
                    continue
                remaining = np.array([self.robot.get_joint_positions()[self.ri],planned[-1]])
                event = None
                break
            else:
                return

    def plant_step(self):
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
        self.last_gripper = self.q[self.grip].copy()
        self.robot.apply_action(ArticulationAction(joint_positions=issued))
        capture = self.video and self.tick % 8 == 0
        self.finger_impulses.clear()
        self.world.step(render=False)
        if self.visitor and self.visitor.entry is not None and self.tick-self.visitor.entry <= 12*HZ:
            q = self.robot.get_joint_positions()
            self.hand_trace.append([self.tick,*map(float,self.visitor.translation.Get()),*q.tolist()])
        loaded = all(self.tick - self.touched.get(side, -1000) <= 2 for side in ("left", "right"))
        self.bilateral_streak = self.bilateral_streak + 1 if loaded else 0
        measured_force = HZ * min(self.finger_impulses.get(side, 0.) for side in ("left", "right"))
        if self.phase in ("close","open","lift") and self.tick % (HZ//5) == 0:
            pair = self.robot.get_measured_joint_efforts(joint_indices=np.asarray(self.grip))
            self.gripper_effort_samples.append(dict(tick=self.tick,bag=self.bag+1,phase=self.phase,
                projected_jaw_effort_n=np.asarray(pair).tolist(),requested_width_m=float(self.q[self.grip].mean()),
                measured_width_m=float(self.robot.get_joint_positions()[self.grip].mean()),
                normal_force_n=[HZ*self.finger_impulses.get(side,0.) for side in ("left","right")]))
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
        if self.predictor and not self.watch and self.tick % (HZ//3)==0:
            self.observe_cameras()
        if self.tick % 4 == 0:
            poses = [np.r_[p,q].tolist() for p,q in (obj.get_world_pose() for obj in self.packets)]
            if self.standing and self.standing.sample(self.tick,self.bag,poses) and self.failure_reason is None:
                self.failure_reason = "Previously shelved pouch fell or left the deck"
            self.trace.append(
                [
                    self.tick,
                    self.bag,
                    self.phase,
                    self.robot.get_joint_positions()[self.ri].tolist(),
                    poses,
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
        self.carry_dynamics = []
        for i, d in enumerate(self.dest):
            self.bag = i
            self.transport = TransportFeedback()
            self.bilateral_streak = 0
            self.touched = {}
            if i:
                self.phase = "wait_for_refill"
                self.hold(0.8)
                centers = ([x.center for x in self.on_shelf] if self.film_observer else
                           [x.get_world_pose()[0] for x in self.packets[:i]])
                tcp = self.arm.fk(self.robot.get_joint_positions()[self.ri])[:3, 3]
                if self.film_observer:
                    previous = self.on_shelf[-1]
                    ends = previous.center + np.array([[-.084],[.084]]) * previous.rotation[:,2]
                    previous_pose = posture(ends, previous.rotation[None])
                else:
                    previous_pts, previous_rot = self.packets[i - 1].state()
                    previous_pose = posture(previous_pts, previous_rot)
                square = (abs(previous_pose["face_yaw_deg"]) <= self.limits["maximum_face_yaw_error_deg"]
                          and self.limits["minimum_backward_lean_deg"] <= previous_pose["backward_lean_deg"] <= self.limits["maximum_backward_lean_deg"]
                          and abs(previous_pose["side_tilt_deg"]) <= self.limits["maximum_side_tilt_deg"])
                if self.film_observer:
                    standing = supported_shelf_pose(previous.center, previous.rotation, self.fixture["deck_z_m"],
                                                    self.fixture["board_x_m"], d.centre[1])
                    self.shelf_handoffs.append(dict(bag=i, tick=self.tick, standing=standing, square=bool(square)))
                    if not standing or self.failure_reason:
                        self.failure_reason = self.failure_reason or "Previously shelved pouch could not be confirmed standing on the deck"
                        break
                elif not square:
                    self.failure_reason = "Previous packet did not settle square against its support"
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
            slot = observed_slot(d, [x.center for x in self.on_shelf] if self.film_observer else
                                 [packet.get_world_pose()[0] for packet in self.packets[:i]], visual=bool(self.film_observer))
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
            if self.film_observer:
                from visual_pouch import PouchPose, UnseenPouch
                self.tool_from_film = None
                self.film_measured_in_grip = False
                self.carry_pose_uncertain = False
                self.fully_observed_welds = False
                self.observed_side_welds = False
                self.recent_welds = False
                from visual_pouch import HeldWelds
                self.held_welds = HeldWelds()
                # The operator registers each single bag on the same white
                # table. Do not require the chest camera to see this location.
                observed = self.feed_mark
                self.last_film = PouchPose(observed.centre, observed.rotation)
                source_ok = True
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
                if self.film_observer:
                    tip = self.arm.fk(self.robot.get_joint_positions()[self.ri])
                    if phase_name == "after_opening":
                        self.tool_from_film = None
                    prior = (self.last_film if self.tool_from_film is None else
                             PouchPose.from_matrix(tip @ self.tool_from_film))
                    try:
                        film = self.locate_film(prior,phase_name)
                    except UnseenPouch:
                        if phase_name == "hover":
                            film = self.observe_from_free_space(phase_name)
                            self.film_measured_in_grip = True
                        elif phase_name == "after_lift" and self.bilateral_streak >= self.limits["minimum_bilateral_contact_ticks"]:
                            # Reach a visible waypoint under an enlarged payload;
                            # the precision approach still needs a fresh fit.
                            film = prior
                        else:
                            raise
                    else:
                        self.carry_pose_uncertain = False
                        self.film_measured_in_grip = self.tool_from_film is not None
                    if self.tool_from_film is not None:
                        tip = self.arm.fk(self.robot.get_joint_positions()[self.ri])
                        self.tool_from_film = np.linalg.solve(tip,film.matrix())
                    normal = np.array([1.,0.,0.])
                    offset = self.fixture["board_x_m"]
                    if self.on_shelf:
                        supporting = self.on_shelf[-1]
                        normal = supporting.rotation[:,0]
                        offset = float(np.quantile(supporting.boundary() @ normal,.04))
                    return (film.boundary(),film.center,film.rotation,normal,offset,
                            self.fixture["deck_z_m"], self.fixture["board_x_m"])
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

            held = None
            for name, path, g, duration in phases(
                self.policy,
                self.arm,
                self.q[self.ri].copy(),
                observed,
                slot,
                i,
                surface,
                self.release_model,
                measured_carry=args.motion_policy != "recorded",
                centered=args.motion_policy in ("centered","seam","supported","indexed"),
                seam_retreat=args.motion_policy in ("seam","supported","indexed"),
                supported=args.motion_policy in ("supported","indexed"),
                indexed=args.motion_policy=="indexed",
                registered_row_y=float(d.centre[1]) if self.film_observer else None,
                measured_joints=(lambda: self.robot.get_joint_positions()[self.ri].copy()) if self.film_observer else None,
            ):
                self.phase = name
                self.phase_start = self.tick
                self.phase_contacts = {}
                start = float(self.q[self.grip[0]])
                command = reference(path)
                learned_phase = ("carry" if name == "carry" else "return" if name == "approach" and i else None)
                conditioning = (learned_phase and (self.predictor or (self.planner and learned_phase=="carry")))
                tracking = TrackingProgress()
                continuous = args.continuous_carry and learned_phase == "carry"
                if continuous:
                    from study_control import chunk_progress
                    duration *= .92
                    previous_velocity = self.robot.get_joint_velocities()[self.ri].copy()
                    dynamics = dict(bag=i+1, speed_limit_rad_s=1.5, acceleration_limit_rad_s2=25.,
                                    peak_speed_rad_s=0., peak_acceleration_rad_s2=0.)
                    self.carry_dynamics.append(dynamics)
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
                    if conditioning and self.watch:
                        if self.await_clear() and name=="carry":
                            index = min(int(u*(len(path)-1)),len(path)-2)
                            self.finish_interrupted_carry(path[index:],held,u,max(.1,duration*(1-u)))
                            break
                        if args.verify_transfer and name=="carry" and k==round(.35*HZ):
                            self.verify_loaded_transfer()
                            index = min(int(u*(len(path)-1)),len(path)-2)
                            self.finish_interrupted_carry(path[index:],held,u,max(.1,duration*(1-u)),
                                                          event=self.grip_events[-1])
                            break
                    if conditioning:
                        # Each chunk starts with new feedback. Interpolate along the
                        # exact linear segments returned by planning-scene validation.
                        chunks = 3
                        n = round(HZ*duration)
                        cut = (k-1)*chunks//n
                        k0,k1 = (cut*n+chunks-1)//chunks, ((cut+1)*n+chunks-1)//chunks
                        if k == k0+1:
                            begin,end = cut*(len(path)-1)//chunks, (cut+1)*(len(path)-1)//chunks
                            clock = ("enter","cruise","exit")[cut] if continuous else "quintic"
                            ordered = self.condition_chunk(path[begin:end+1],learned_phase,cut/chunks,held,(k1-k0)/HZ,clock)
                            arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(ordered,axis=0),axis=1))]
                            if arc[-1] < 1e-9:
                                arc = np.linspace(0,1,len(ordered))
                            else:
                                arc /= arc[-1]
                        fraction = (k-k0)/(k1-k0)
                        local_phase = chunk_progress(fraction,clock) if continuous else smooth(fraction)
                        self.q[self.ri] = [np.interp(local_phase,arc,ordered[:,j]) for j in range(7)]
                    else:
                        self.q[self.ri] = command(u)
                    self.q[self.grip] = start + (g - start) * smooth(u)
                    self.step()
                    if continuous:
                        velocity = self.robot.get_joint_velocities()[self.ri]
                        peak_speed = float(np.max(abs(velocity)))
                        peak_acceleration = float(np.max(abs(velocity-previous_velocity)))*HZ
                        dynamics["peak_speed_rad_s"] = max(peak_speed,dynamics["peak_speed_rad_s"])
                        dynamics["peak_acceleration_rad_s2"] = max(peak_acceleration,dynamics["peak_acceleration_rad_s2"])
                        if peak_speed > dynamics["speed_limit_rad_s"] or peak_acceleration > dynamics["acceleration_limit_rad_s2"]:
                            self.failure_reason = "Continuous carry exceeded its simulated joint dynamics envelope"
                        previous_velocity = velocity.copy()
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
                if name == "close":
                    # Use the registered pickup pose common to the baseline for
                    # the collision envelope. Never supply object state to the network.
                    source_tf = np.eye(4)
                    source_tf[:3,:3],source_tf[:3,3] = observed.rotation,observed.centre
                    held = np.linalg.solve(self.arm.fk(self.robot.get_joint_positions()[self.ri]), source_tf)
                    if self.film_observer:
                        self.tool_from_film = held.copy()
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
                if args.effort_probe and name=="open":
                    (args.out/"effort-probe.json").write_text(json.dumps(self.gripper_effort_samples,indent=2))
                    self.close()
                    return
                if name == "lift" and (
                    (not self.film_observer and pos[2] - observed.centre[2] < self.limits["minimum_lift_m"])
                    or self.bilateral.get(i, 0)
                    < self.limits["minimum_bilateral_contact_ticks"]
                ):
                    self.failure_reason = (
                        "Bilateral lift was not observed at the receiving table"
                    )
                    break
            if self.failure_reason:
                break
            if self.film_observer:
                self.on_shelf.append(self.locate_film(self.last_film, "row_inspection"))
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
            inputs=fingerprints, chunk_policy=args.chunk_policy, visual_servo=args.visual_servo, visual_observations=self.camera_poses, continuous_carry=args.continuous_carry, carry_dynamics=self.carry_dynamics, contact_refinement=args.contact_refinement, empty_scene_physics=args.empty_scene_physics, moveit_planning=bool(self.planner),
            hand_observer=self.watch.report() if self.watch else None, verify_transfer=args.verify_transfer,
            visitor=args.visitor,depth_backdrop=args.depth_backdrop,
            visitor_contacts=sorted(self.visitor_contacts),withdrawal_events=self.withdrawal_events,
            learned_queries=self.query_log, planning=self.planning_log, jaw_effort_samples=self.gripper_effort_samples,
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
            previous_pouch_contacts=sorted(self.previous_contacts),
            shelved_bag_support_contacts=sorted(self.pouch_support_contacts),
            shelf_handoffs=self.shelf_handoffs,
            earlier_pouches_standing=self.standing.report() if self.standing else None,
            unexpected_packet_contacts=unrelated,
            arm_fixture_or_self_contacts=arm_contacts,
            phases=self.log,
            contact_pairs=self.contacts,
        )
        if self.standing:
            report.update(contact_outcome(report, self.standing, self.dest[0].centre[1], self.limits))
            report["passed"] = report["task_completed"]
        (args.out / f"seed-{self.seed}.json").write_text(json.dumps(report, indent=2))
        print(
            "RESULT",
            self.seed,
            report["passed"],
            [a["checks"] for a in audits],
            flush=True,
        )

    def close(self):
        if self.hand_trace:
            np.savez_compressed(args.out/f"seed-{self.seed}-visitor.npz", samples=np.asarray(self.hand_trace),
                                names=np.asarray(self.names), hz=HZ)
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
            if args.standing_probe:
                from standing_probe import evaluate
                evaluate(trial,args.out,HZ)
                trial.close()
            elif args.visual_pose_bench:
                from visual_pose_bench import evaluate
                evaluate(trial,args.out,args.geometry_dir,grip_dir/"taught-route.json",HZ)
                trial.close()
            elif args.sensor_probe:
                view = trial.observe_cameras()
                np.savez_compressed(args.out/"sensor-probe.npz", **view)
                trial.close()
            else:
                trial.run()
        except (ValueError, RuntimeError, TimeoutError) as exc:
            trial.close()
            (args.out/f"seed-{seed}-trace.json").write_text(json.dumps(trial.trace))
            (args.out / f"seed-{seed}.json").write_text(
                json.dumps(
                    dict(
                        seed=seed, chunk_policy=args.chunk_policy, visual_servo=args.visual_servo, visual_observations=trial.camera_poses, learned_queries=trial.query_log, planning=trial.planning_log, jaw_effort_samples=trial.gripper_effort_samples,
                        moveit_planning=bool(trial.planner), inputs=fingerprints, continuous_carry=args.continuous_carry, carry_dynamics=getattr(trial,"carry_dynamics",[]),
                        hand_observer=trial.watch.report() if trial.watch else None, verify_transfer=args.verify_transfer,
                        visitor=args.visitor,depth_backdrop=args.depth_backdrop,
                        visitor_contacts=sorted(trial.visitor_contacts), withdrawal_events=trial.withdrawal_events,
                        previous_pouch_contacts=sorted(trial.previous_contacts),
                        shelved_bag_support_contacts=sorted(trial.pouch_support_contacts),
                        shelf_handoffs=trial.shelf_handoffs,
                        earlier_pouches_standing=trial.standing.report() if trial.standing else None,
                        unexpected_packet_contacts=sorted(trial.wrong_contacts),
                        task_completed=False, display_quality_passed=None, passed=False, motion_policy=args.motion_policy, grip_policy=args.grip_policy, condition=args.condition,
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
except Exception:
    import traceback
    traceback.print_exc()
    raise
finally:
    simulation_app.close()
