"""Site inputs for the attended New NUC fixed-route test."""

import hashlib
import json
import math
import re
from pathlib import Path
from xml.etree import ElementTree

from route import ARM, JOINTS, LEFT_FINGER, joint_limits

NUC = "tidybot_openarm_new"
HOSTNAME = "hrc631-NUC"
CONTROL_NAMESPACE = "/openarm_dev_lab"
CAMERAS = {"camera1": "243522070379", "fixed_left": "327322062928"}
GRASP_STAGES = ("approach", "lift", "transfer", "seat", "withdraw")
HAND_HEAD = "d90a218cabf525dab8f2e1efc09fed42b06d79af3a4a74e2887d866e42076ff9"
STOP_TOPIC = "/cod_grasp/hand_stop"
OBSTACLE_TOPIC = "/cod_grasp/obstacle_stop"
HEARTBEAT_TOPIC = "/cod_grasp/fixed_guard"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def domain(value):
    if type(value) is not int or not 0 <= value <= 232:
        raise ValueError("Set the observed ROS domain ID in the New NUC profile")
    return value


def bounds(value):
    if (not isinstance(value, list) or len(value) != 2
            or any(not isinstance(row, list) or len(row) != 3 for row in value)
            or any(type(x) not in (int, float) or not math.isfinite(x) for row in value for x in row)
            or any(lo >= hi for lo, hi in zip(*value))):
        raise ValueError("Set measured workspace min/max in openarm_body_link0 (metres)")
    return value


def pose(value, limits, label):
    if (not isinstance(value, list) or len(value) != len(limits)
            or any(type(q) not in (int, float) or not math.isfinite(q) or not lo <= q <= hi
                   for q, (lo, hi) in zip(value, limits))):
        raise ValueError(f"{label} must list {len(limits)} finite joints inside the New NUC URDF limits")
    return tuple(value)


def control_namespace(value):
    if not isinstance(value, str) or (value != "/" and not re.fullmatch(r"(/[A-Za-z_][A-Za-z0-9_]*)+", value)):
        raise ValueError("Set control_namespace to the New NUC ROS namespace, e.g. /openarm_dev_lab")
    return value


class Profile:
    def __init__(self, path, *, perception_only=False):
        path = Path(path).resolve()
        raw = json.loads(path.read_text())
        self.control_domain = domain(raw.get("control_domain"))
        self.control_namespace = control_namespace(raw.get("control_namespace", CONTROL_NAMESPACE))
        self.camera_domain = domain(raw.get("camera_domain"))
        self.container = raw.get("ros_container")
        if not isinstance(self.container, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.container):
            raise ValueError("Set ros_container to the running New NUC ROS environment")
        self.camera_container = raw.get("camera_container", self.container)
        if not isinstance(self.camera_container, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.camera_container):
            raise ValueError("Set camera_container to the New NUC container hosting both RealSense nodes")
        self.buses = raw.get("arm_can", {})
        if not perception_only and (set(self.buses) != set(ARM) or set(self.buses.values()) != {"can1", "can2"}):
            raise ValueError("Confirm the left/right PCAN wiring and enter can1/can2. can0 belongs to the base")
        self.cameras = raw.get("camera_topics", {})
        if set(self.cameras) != set(CAMERAS):
            raise ValueError("Provide both actual ROS camera namespaces and optical frames")
        for name, entry in self.cameras.items():
            for key in ("node", "prefix"):
                if not isinstance(entry.get(key), str) or not re.fullmatch(r"/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+", entry[key]):
                    raise ValueError(f"Set {name} camera {key} to its full ROS name")
            if not isinstance(entry.get("frame"), str) or not re.fullmatch(r"[A-Za-z0-9_]+", entry["frame"]):
                raise ValueError(f"Set {name} camera optical frame")
        if len({entry["prefix"] for entry in self.cameras.values()}) != 2:
            raise ValueError("Chest and wrist must use distinct camera topics")
        self.workspace = bounds(raw.get("workspace_bounds_m"))
        for key in ("workcell", "mount", "hand_checkpoint"):
            if not isinstance(raw.get(key), str) or not raw[key]:
                raise ValueError(f"Set {key} to an accepted New NUC calibration or checkpoint")
            setattr(self, key, (path.parent / raw[key]).resolve())
        self.urdf = self.workcell / "native.urdf"
        self.robot_sha = sha256(self.urdf)
        self.limits = joint_limits(self.urdf.read_text())
        if sha256(self.hand_checkpoint) != HAND_HEAD:
            raise ValueError("Hand checkpoint does not match the tested stage E model")
        self.request = json.loads((self.workcell / "request.json").read_text())
        if self.request.get("scene", {}).get("fixture") == "x9-b3-037":
            raise ValueError("Use a surveyed physical shelf workcell, not the Isaac store fixture")
        # Separate launches must agree on the workspace and measured camera mount.
        proof = [sha256(path), self.robot_sha, sha256(self.workcell / "request.json"), sha256(self.mount),
                 self.control_namespace]
        self.guard_digest = hashlib.sha256("".join(proof).encode()).hexdigest()
        calibration = json.loads(self.mount.read_text())
        if calibration.get("cameras") != CAMERAS or calibration.get("robot_sha256") != self.robot_sha:
            raise ValueError("Mount calibration must match the New NUC cameras and URDF")
        if not perception_only:
            if not isinstance(raw.get("route"), str) or not raw["route"]:
                raise ValueError("Set route to the joint waypoints checked on this workcell")
            self.read_route(path.parent / raw["route"])
            self.verify_robot(self.urdf.read_text())

    def verify_robot(self, xml):
        if hashlib.sha256(xml.encode()).hexdigest() != self.robot_sha:
            raise ValueError("Live robot description differs from the New NUC profile URDF")
        robot = ElementTree.fromstring(xml)
        for side, bus in self.buses.items():
            hardware = robot.find(f"./ros2_control[@name='openarm_{side}_hardware_interface']/hardware")
            if (hardware is None or hardware.findtext("plugin") != "openarm_hardware/OpenArm_v10HW"
                    or hardware.findtext("param[@name='can_interface']") != bus):
                raise ValueError(f"New NUC live URDF has the wrong {side} hardware or CAN interface")

    def read_route(self, path):
        route = json.loads(path.read_text())
        if (route.get("robot_sha256") != self.robot_sha
                or route.get("workcell_sha256") != sha256(self.workcell / "request.json")):
            raise ValueError("Fixed route must reference the accepted robot and surveyed workcell")
        left = route.get("left_poses", {})
        if not left or not all(re.fullmatch(r"[a-z][a-z0-9_-]*", name) for name in left):
            raise ValueError("Provide named measured left-arm poses")
        self.left = {name: pose(q, self.limits[:7], f"left {name}") for name, q in left.items()}
        self.default_left = route.get("default_left")
        if self.default_left not in self.left:
            raise ValueError("Set default_left to a named left observation pose")
        self.home_left = route.get("home_left", self.default_left)
        if not isinstance(self.home_left, str) or self.home_left not in self.left:
            raise ValueError("Set home_left to a named left-arm start pose")
        self.right_park = pose(route.get("right_park"), self.limits[7:14], "right_park")
        self.open_m, = pose([route.get("open_m")], self.limits[-1:], "open_m")
        if not .018 <= self.open_m <= .044:
            raise ValueError("Set the measured pickup and release opening between 18 and 44 mm")
        from geometry import rigid
        self.pouch_in_tool = rigid(route.get("pouch_in_tool")).tolist()
        self.placed_pouch = bounds(route.get("placed_pouch_bounds_m"))
        obstacles = self.request.get("fixed_obstacles")
        if not isinstance(obstacles, dict) or not obstacles or not {"support", "shelf"} <= set(obstacles):
            raise ValueError("The measured MoveIt scene needs support and shelf collision geometry")
        for name, bound in obstacles.items():
            if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name) or name == "placed_fixed_pouch":
                raise ValueError("Invalid fixed collision object identifier")
            bounds(bound)
        right = route.get("right_stages", {})
        if set(right) != set(GRASP_STAGES):
            raise ValueError("Supply approach, lift, transfer, seat and withdraw waypoints")
        self.right = {}
        for name in GRASP_STAGES:
            if not isinstance(right[name], list) or not 1 <= len(right[name]) <= 128:
                raise ValueError(f"{name} needs between 1 and 128 taught waypoints")
            self.right[name] = tuple(pose(q, self.limits[7:14], name) for q in right[name])
        if self.right["withdraw"][-1] != self.right_park:
            raise ValueError("The last withdraw waypoint must be right_park")
        if not (self.workcell / "robot.srdf").is_file():
            raise ValueError("Provide the MoveIt SRDF for the surveyed workcell")
