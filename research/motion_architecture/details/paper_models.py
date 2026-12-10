"""Editable model diagrams using the OpenArm overview's panel style."""
import json
from pathlib import Path

import numpy as np

from drawing import AMBER, BLUE, INK, MUTED, PURPLE, TEAL, Figure

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "results/motion_architecture/assets"
BLUE_BG, BLUE_CARD = "#F0F5FA", "#E1EDF7"
TEAL_BG, TEAL_CARD = "#EDF7F5", "#DCEFE9"
AMBER_BG, AMBER_CARD = "#FBF6ED", "#FFF1D8"
PURPLE_BG, PURPLE_CARD = "#F5F2FA", "#EAE5F3"
RED = "#A35950"


def curves(fig, key, values, x, y, width, height, colors, axes=False):
    low, high = values.min(), values.max()
    fig.path(key + "-axis", [(x, y + height), (x + width, y + height)],
             MUTED, head=False, width=1)
    if axes:
        fig.path(key + "-axis-y", [(x, y), (x, y + height)], MUTED, head=False, width=1)
    phases = np.linspace(x, x + width, len(values))
    for index, series in enumerate(values.T):
        points = list(zip(phases, y + height * (1 - (series - low) / (high - low))))
        fig.path(f"{key}-{index}", points, colors[index % len(colors)], head=False, width=1.8)


def gaussian(fig, key, x, y, width, height):
    phases = np.linspace(0, 1, 101)
    values = np.exp(-0.5 * ((phases[:, None] - np.arange(17) / 16) / 0.071875) ** 2)
    curves(fig, key, values / values.sum(axis=1, keepdims=True),
           x, y, width, height, [BLUE, TEAL, AMBER, PURPLE])


def temporal():
    f = Figure("temporal-pointcloud-detail", "Temporal MASt3R perception",
               "Chest RGB, metric pointmaps and recurrent voxel occupancy", height=1235)
    f.group("image-panel", 30, 130, 470, 416, "A   Chest camera",
            "Previous and current observations", TEAL, TEAL_BG)
    f.group("backbone-panel", 530, 130, 970, 416, "B   Image-pair backbone",
            "Pretrained MASt3R with a shared encoder", BLUE, BLUE_BG)
    f.group("lift-panel", 1530, 130, 840, 416, "C   Geometry and features",
            "Calibrated lifting into the robot base frame", TEAL, TEAL_BG)
    f.group("memory-panel", 30, 605, 620, 575, "D   Voxel memory",
            "Carry geometric and learned state forward", PURPLE, PURPLE_BG)
    f.group("cnn-panel", 680, 605, 1020, 575, "E   3D encoder–decoder",
            "Multiscale spatial features at time t", TEAL, TEAL_BG)
    f.group("scene-panel", 1730, 605, 640, 575, "F   Collision scene",
            "Metric points and retained occupancy", AMBER, AMBER_BG)

    f.pic("chest", ASSETS / "chest-rgb.jpg", 55, 225, 420, 236.25, "image-panel")
    f.text("chest-label", 55, 481, 420, "Recorded chest RGB", 23, TEAL, True, "image-panel")
    f.path("rgb-previous", [(475, 335), (515, 335), (515, 280), (665, 280)],
           BLUE, source="chest", target="encoder-prev")
    f.path("rgb-current", [(515, 335), (515, 438), (665, 438)], BLUE, target="encoder-current")
    f.text("prev-frame", 550, 248, 105, "I(t−1)", 20, BLUE)
    f.text("current-frame", 550, 405, 105, "I(t)", 20, BLUE)
    for name, y in [("prev", 246), ("current", 404)]:
        f.stack("encoder-" + name, 665, y, 165, 68, BLUE_CARD, BLUE)
        f.label(name + "-encoder-name", 670, y + 23, 155, "ViT encoder", 21, BLUE, True)
        f.stack("decoder-" + name, 1015, y, 165, 68, BLUE_CARD, BLUE)
        f.label(name + "-decoder-name", 1020, y + 23, 155,
                "Decoder " + ("B" if name == "prev" else "A"), 21, BLUE, True)
        f.link(name + "-decode", "encoder-" + name, "decoder-" + name, BLUE)
    f.path("shared", [(746, 314), (746, 338)], BLUE, head=False, dashed=True)
    f.path("shared-bottom", [(746, 378), (746, 404)], BLUE, head=False, dashed=True)
    f.label("shared-label", 655, 349, 180, "Shared weights", 19, BLUE)
    f.path("cross-down", [(1060, 314), (1060, 404)], TEAL,
           source="decoder-prev", target="decoder-current")
    f.path("cross-up", [(1136, 404), (1136, 314)], TEAL,
           source="decoder-current", target="decoder-prev")
    f.text("cross-label", 856, 349, 190, "Cross-attention", 19, TEAL)

    f.module("original-tail", 1280, 246, 190, 68, "Original tail", BLUE, BLUE_CARD)
    f.module("adapted-tail", 1280, 404, 190, 68, "Adapted tail", AMBER, AMBER_CARD)
    f.path("multiscale", [(1180, 438), (1225, 438), (1225, 280), (1280, 280)],
           BLUE, source="decoder-current", target="original-tail")
    f.text("multiscale-label", 1255, 327, 225, "Multiscale taps", 19, BLUE)
    f.path("feature-tokens", [(1225, 438), (1280, 438)], AMBER, target="adapted-tail")
    f.module("dpt", 1560, 246, 195, 68, "DPT head", BLUE, BLUE_CARD)
    f.link("geometry-head", "original-tail", "dpt", BLUE)
    f.module("metric-z", 2055, 246, 275, 68, "Metric depth", BLUE, BLUE_CARD)
    f.link("pointmap-z", "dpt", "metric-z", BLUE)
    f.text("pointmap-label", 1820, 247, 225, "Pointmap Z", 21, BLUE)
    f.module("anchor", 2055, 155, 275, 46, "D₀ at t0 only", BLUE, "white", 20)
    f.path("anchor-scale", [(2193, 201), (2193, 246)], BLUE,
           source="anchor", target="metric-z")
    f.module("projector", 1560, 404, 195, 68, "Projector", TEAL, TEAL_CARD)
    f.link("adapt-project", "adapted-tail", "projector", TEAL)
    f.module("voxel-lift", 2055, 404, 275, 68, "Voxel lift", TEAL, TEAL_CARD)
    f.link("project-lift", "projector", "voxel-lift", TEAL)
    f.text("feature-label", 1815, 405, 225, "Image features", 21, TEAL)
    f.path("depth-lift", [(2193, 314), (2193, 404)], BLUE,
           source="metric-z", target="voxel-lift")
    f.text("calibration", 2210, 356, 115, "K, T", 20, BLUE)
    f.path("lift-evidence", [(2193, 472), (2193, 569), (42, 569), (42, 758), (55, 758)],
           TEAL, source="voxel-lift", target="evidence")
    f.text("lift-label", 540, 550, 330, "Lifted geometry and features", 18, TEAL)

    f.card("evidence", 55, 719, 280, 90, "Current evidence", ["E(t), F(t)"],
           TEAL, "white")
    f.rect("memory", 55, 846, 280, 180, "white", PURPLE)
    for name, x, label in [("learned", 82, "H(t−1)"), ("geometry", 214, "G(t−1)")]:
        f.cube(name + "-memory", x, 865, 91, 91, PURPLE_CARD, PURPLE)
        f.label(name + "-memory-label", x - 8, 970, 107, label, 20, PURPLE, True)
    f.module("fusion", 382, 818, 240, 92, "Fuse / update", PURPLE, PURPLE_CARD)
    f.path("current-fuse", [(335, 766), (356, 766), (356, 841), (382, 841)],
           TEAL, source="evidence", target="fusion")
    f.path("state-fuse", [(335, 935), (356, 935), (356, 887), (382, 887)],
           PURPLE, source="memory", target="fusion")
    f.path("state-recur", [(502, 910), (502, 1084), (195, 1084), (195, 1026)],
           PURPLE, dashed=True, source="fusion", target="memory")
    f.text("recur-label", 225, 1100, 375, "H(t), G(t) → next frame", 22, PURPLE, True)
    f.path("fused-input", [(622, 864), (710, 864), (710, 932), (748, 932)],
           TEAL, source="fusion", target="encoder-local")
    f.text("fused-caption", 523, 927, 125, "Fused volume", 17, PURPLE)

    # Two same-frame skip links sit above the contraction and expansion path.
    volumes = [
        ("encoder-local", 748, 850, 98, 158, "Local"),
        ("encoder-middle", 920, 908, 106, 125, "Middle"),
        ("bottleneck", 1100, 975, 136, 93, "Bottleneck"),
        ("decoder-middle", 1315, 908, 106, 125, "Middle"),
        ("decoder-local", 1500, 850, 98, 158, "Local"),
    ]
    for key, x, y, width, height, label in volumes:
        f.cube(key, x, y, width, height, TEAL_CARD, TEAL)
        f.label(key + "-label", x - 8, y + height + 11, width + 16, label, 18, TEAL, True)
    for (src, x, y, width, height, _), (dst, xx, yy, _, hh, _) in zip(volumes, volumes[1:]):
        cy, dy = y + height / 2, yy + hh / 2
        mid = (x + width + xx) / 2
        f.path(src + "-to-" + dst, [(x + width, cy), (mid, cy), (mid, dy), (xx, dy)],
               TEAL, source=src, target=dst)
    f.path("skip-local", [(797, 850), (797, 757), (1549, 757), (1549, 850)],
           BLUE, source="encoder-local", target="decoder-local")
    f.path("skip-middle", [(973, 908), (973, 825), (1368, 825), (1368, 908)],
           BLUE, source="encoder-middle", target="decoder-middle")
    f.label("skip-local-label", 1070, 726, 220, "Skip concat", 20, BLUE)
    f.label("skip-middle-label", 1070, 794, 220, "Skip concat", 20, BLUE)
    f.label("encoder-label", 710, 1122, 340, "3D encoder", 24, TEAL, True)
    f.label("decoder-label", 1300, 1122, 360, "3D decoder", 24, TEAL, True)

    f.module("labels", 1760, 710, 246, 73, "Voxel labels", TEAL, TEAL_CARD)
    f.module("scene-builder", 2048, 710, 290, 73, "Scene builder", AMBER, AMBER_CARD)
    f.path("logits", [(1598, 925), (1650, 925), (1650, 746), (1760, 746)],
           TEAL, source="decoder-local", target="labels")
    f.text("argmax-label", 1570, 710, 158, "Logits → argmax", 17, TEAL)
    f.link("labels-scene", "labels", "scene-builder", TEAL)
    f.path("metric-scene", [(2330, 280), (2353, 280), (2353, 686), (2280, 686), (2280, 710)],
           BLUE, source="metric-z", target="scene-builder")
    f.text("scene-classes", 1760, 796, 310, "Free · fixture · pouch", 19, TEAL)
    f.path("scene-preview", [(2193, 783), (2193, 826)], AMBER,
           source="scene-builder", target="scene")
    f.pic("scene", ASSETS / "temporal-scene.png", 1760, 826, 578, 343)
    f.text("footer", 32, 1199, 2330,
           "Solid arrows   Data flow     ·     Dashed arrow   Recurrent voxel state", 19, MUTED)
    return f


def pose_glyph(f, x, y):
    f.rect("pose-palm", x - 36, y - 17, 72, 17, BLUE_CARD, BLUE)
    f.rect("pose-finger-left", x - 36, y, 12, 44, BLUE_CARD, BLUE)
    f.rect("pose-finger-right", x + 24, y, 12, 44, BLUE_CARD, BLUE)
    f.path("pose-axis-z", [(x, y + 8), (x, y - 49)], BLUE, width=2)
    f.path("pose-axis-y", [(x, y + 8), (x + 66, y + 8)], TEAL, width=2)
    f.path("pose-axis-x", [(x, y + 8), (x - 49, y + 56)], AMBER, width=2)


def motion():
    f = Figure("rbf-ik-moveit-detail", "Demonstration-guided motion generation",
               "Gaussian RBF, constrained inverse kinematics and MoveIt", height=1275)
    f.group("train-panel", 30, 130, 2340, 321, "A   Training",
            "Fit carry and return from recorded demonstrations", BLUE, BLUE_BG)
    f.group("inference-panel", 30, 509, 940, 699, "B   Motion inference",
            "Learned joint reference + task-conditioned IK", TEAL, TEAL_BG)
    f.group("planning-panel", 1000, 509, 800, 699, "C   MoveIt planning",
            "Measured joints + complete remaining path", AMBER, AMBER_BG)
    f.group("execution-panel", 1830, 509, 540, 699, "D   Execution",
            "", PURPLE, PURPLE_BG)

    f.pic("demo", ASSETS / "demonstration.jpg", 55, 215, 340, 191.25, "train-panel")
    f.text("demo-caption", 55, 420, 390, "Hand-guided demonstration", 19, BLUE, True, "train-panel")
    f.module("phase-align", 475, 254, 265, 76, "Phase alignment", BLUE, "white", 24)
    f.path("demo-qg", [(395, 292), (475, 292)], BLUE, source="demo", target="phase-align")
    f.text("qg-label", 406, 257, 66, "q, g", 20, BLUE)
    f.rect("train-basis-card", 840, 216, 370, 147, "white", BLUE)
    f.text("train-basis-title", 860, 230, 325, "Gaussian basis", 23, BLUE, True)
    gaussian(f, "fit-basis", 866, 267, 318, 76)
    f.path("phase-to-basis", [(740, 292), (840, 292)], BLUE,
           source="phase-align", target="train-basis-card")
    f.text("phase-fit-label", 782, 253, 40, "s", 20, BLUE)
    f.module("ridge", 1380, 254, 315, 76, "Ridge regression", BLUE, BLUE_CARD, 25)
    f.path("features-fit", [(1210, 292), (1380, 292)], BLUE,
           source="train-basis-card", target="ridge")
    f.text("fit-feature-label", 1270, 251, 80, "Φ", 23, BLUE)
    f.path("supervision", [(608, 330), (608, 398), (1538, 398), (1538, 330)],
           BLUE, source="phase-align", target="ridge")
    f.text("target-label", 890, 412, 400, "Supervision   Y = [q, g]", 19, BLUE)
    f.card("weights", 1850, 232, 475, 116, "Learned weights W", ["Carry and return"], BLUE, BLUE_CARD)
    f.cube("weight-matrix", 2200, 251, 88, 76, "#F8FBFE", BLUE)
    f.path("fit-W", [(1695, 292), (1850, 292)], BLUE, source="ridge", target="weights")
    f.path("transfer-W", [(2088, 348), (2088, 478), (810, 478), (810, 613)],
           BLUE, dashed=True, source="weights", target="readout")
    f.text("learned-transfer-label", 1220, 454, 300, "W to inference readout", 18, BLUE)

    f.module("phase", 55, 613, 145, 72, "Phase s", TEAL, "white")
    f.rect("basis-card", 250, 605, 354, 91, "white", TEAL)
    gaussian(f, "use-basis", 273, 625, 308, 49)
    f.module("readout", 660, 613, 282, 72, "RBF readout", BLUE, BLUE_CARD, 24)
    f.path("phase-features", [(200, 649), (250, 649)], TEAL, source="phase", target="basis-card")
    f.path("features-readout", [(604, 649), (660, 649)], BLUE, source="basis-card", target="readout")
    f.rect("joint-reference", 55, 742, 520, 239, "white", BLUE)
    f.text("joint-title", 78, 758, 469, "Seven-joint reference", 25, BLUE, True)
    reference = json.loads((ASSETS / "rbf-reference-samples.json").read_text())
    curves(f, "joint-curve", np.asarray(reference["q_reference"]), 85, 819, 455, 105,
           [BLUE, TEAL, AMBER, PURPLE, "#BD5E75", "#6B8D36", "#738190"], axes=True)
    f.label("reference-axis", 85, 942, 455, "Motion phase", 18, MUTED)
    f.path("readout-reference", [(752, 685), (752, 717), (320, 717), (320, 742)],
           BLUE, source="readout", target="joint-reference")

    f.rect("pose-card", 625, 742, 317, 239, "white", TEAL)
    f.text("pose-title", 648, 758, 275, "Pick / place poses", 23, TEAL, True)
    pose_glyph(f, 709, 858)
    f.module("ik", 798, 825, 119, 62, "IK", TEAL, TEAL_CARD, 23)
    f.path("pose-ik", [(780, 855), (798, 855)], TEAL, target="ik")
    f.path("seed-ik", [(858, 931), (858, 887)], MUTED, target="ik")
    f.text("model-seed-label", 654, 936, 260, "Robot model + seed", 19, MUTED)
    f.module("adapt", 105, 1080, 372, 79, "Adapt endpoints", TEAL, TEAL_CARD, 24)
    f.module("shape", 527, 1080, 415, 79, "Cartesian shaping + IK", TEAL, TEAL_CARD, 24)
    f.path("reference-adapt", [(307, 981), (307, 1080)], BLUE,
           source="joint-reference", target="adapt")
    f.path("ik-endpoints", [(917, 856), (930, 856), (930, 1017), (413, 1017), (413, 1080)],
           TEAL, source="ik", target="adapt")
    f.text("endpoint-label", 521, 1034, 270, "IK endpoints  qₐ, qᵦ", 20, TEAL)
    f.link("adapt-shape", "adapt", "shape", TEAL)

    f.pic("rviz", ASSETS / "moveit-rviz.png", 1025, 610, 419, 320)
    f.text("rviz-caption", 1025, 948, 405, "Recorded RViz scene", 21, AMBER, True)
    f.card("check", 1498, 660, 275, 102, "Check remaining path", ["Robot + held pouch"], AMBER, AMBER_CARD, size=18)
    f.path("scene-check", [(1444, 675), (1498, 675)], AMBER, source="rviz", target="check")
    f.card("profile", 1025, 1068, 352, 92, "Quintic Profile", ["Time-parameterized path"], AMBER, AMBER_CARD, size=19)
    f.path("shape-profile", [(942, 1119), (1025, 1119)], TEAL,
           source="shape", target="profile")
    f.path("profile-check", [(1377, 1105), (1470, 1105), (1470, 724), (1498, 724)],
           AMBER, source="profile", target="check")
    f.card("repair", 1498, 865, 275, 95, "Reconnect / replan", ["OMPL RRTConnect"], AMBER, AMBER_CARD, size=19)
    f.path("blocked-repair", [(1606, 762), (1606, 865)], AMBER,
           source="check", target="repair")
    f.text("blocked-label", 1505, 796, 94, "Blocked", 18, AMBER)
    f.path("repair-profile", [(1525, 960), (1525, 985), (1492, 985), (1492, 1181), (1201, 1181), (1201, 1160)],
           AMBER, source="repair", target="profile")
    f.text("retime-label", 1230, 1187, 229, "Retime + recheck", 19, AMBER)
    f.module("hold", 1522, 1078, 225, 72, "HOLD", RED, "#FBF0EE", 24)
    f.path("repair-fail", [(1635, 960), (1635, 1078)], RED, source="repair", target="hold")
    f.text("no-route-label", 1654, 1009, 120, "No route", 18, RED)

    f.module("execution", 1865, 563, 470, 54, "Validated trajectory", PURPLE, PURPLE_CARD, 23)
    f.path("pass-execution", [(1773, 711), (1815, 711), (1815, 590), (1865, 590)],
           TEAL, source="check", target="execution")
    f.text("clear-label", 1702, 634, 97, "Clear", 19, TEAL)
    f.rect("sim-card", 1865, 644, 470, 256, "white", PURPLE)
    f.text("sim-title", 1885, 656, 420, "Isaac / PhysX", 24, PURPLE, True)
    f.pic("sim", ASSETS / "isaac-execution.png", 1948, 692, 304, 181)
    f.text("sim-caption", 1885, 877, 420, "Joint position targets", 17, MUTED)
    f.rect("native-card", 1865, 922, 470, 256, "white", PURPLE)
    f.text("native-title", 1885, 934, 420, "Physical OpenArm", 24, PURPLE, True)
    f.pic("physical", ASSETS / "physical-openarm.jpg", 1940, 971, 320, 180)
    f.text("native-caption", 1885, 1155, 430, "ROS 2 JointTrajectoryController", 17, MUTED)
    f.path("execute-sim", [(2099, 617), (2099, 644)], PURPLE,
           source="execution", target="sim-card")
    f.path("execute-native", [(1865, 600), (1847, 600), (1847, 1050), (1865, 1050)],
           PURPLE, source="execution", target="native-card")
    f.path("sim-feedback", [(2335, 769), (2383, 769), (2383, 1024)], PURPLE,
           head=False, dashed=True, source="sim-card")
    f.path("feedback", [(2335, 1024), (2383, 1024), (2383, 1245), (1786, 1245),
                        (1786, 796), (1744, 796), (1744, 762)],
           PURPLE, dashed=True, source="native-card", target="check")
    f.text("feedback-label", 1860, 1219, 498, "Measured joints q(t) + execution status", 19, PURPLE)
    return f
