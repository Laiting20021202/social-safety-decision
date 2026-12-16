"""Draw one academic comparison plate using original JPEGs and measured 3D support."""

import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

root = Path(sys.argv[2]).resolve()
font = Path(sys.argv[1])
styles = {
    "T": font / "Times New Roman.ttf",
    "B": font / "Times New Roman-Bold.ttf",
    "S": Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    "H": Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
}
for key, path in styles.items():
    pdfmetrics.registerFont(TTFont(key, str(path)))
stat = pd.read_csv(root / "analysis/summary.csv").set_index(["stratum", "method"])
dyn = (
    pd.read_csv(root / "analysis/motion_summary.csv")
    .set_index(["threshold_mm", "metric", "method"])
    .sort_index()
)
cases = json.loads((root / "panels/examples.json").read_text())
methods = ["single", "octomap", "bgk", "temporal"]
names = ["Per update", "OctoMap", "BGK", "Ours"]
W, H = 1600, 900
c = canvas.Canvas(str(root / "OpenArm_Method_Detail.pdf"), pagesize=(W, H), pageCompression=1)
c.setTitle("OpenArm | Mapping fixed and moving pouches with MASt3R")
c.setAuthor("OpenArm shelf study")
ink = "#14273C"
muted = "#41586B"
teal = "#006E67"
soft = "#AFBFCA"
hit = "#00F1C3"
miss = "#FFB52C"


def label(x, y, s, size=18, face="S", color=ink, align="left", limit=None):
    if limit and pdfmetrics.stringWidth(s, face, size) > limit:
        print("wide", s, round(pdfmetrics.stringWidth(s, face, size)), limit)
    c.setFont(face, size)
    c.setFillColor(HexColor(color))
    fn = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align]
    fn(x, H - y, s)


def rule(x, y, x2, color=soft, thickness=1):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(thickness)
    c.line(x, H - y, x2, H - y)


def marker(x, y, r, color):
    c.setFillColor(HexColor(color))
    c.setStrokeColor(HexColor("#153037"))
    c.setLineWidth(0.65)
    c.circle(x, H - y, r, stroke=1, fill=1)


def pct(value):
    return ">99.9%" if 0.9995 <= value < 1 else f"{100 * value:.1f}%"


def panel(case, info, key, x, y, width):
    height = width * 360 / 640
    c.drawImage(
        str(root / "panels" / (case["example"] + "-0.jpg")), x, H - y - height, width, height
    )
    if key is None:
        return
    sparse = len(info[key]) < 100
    c.saveState()
    for flag, color in ((0, miss), (1, hit)):
        path = c.beginPath()
        for (u, v), value in zip(info["uv"][0], info[key]):
            if value == flag and u >= 0:
                path.circle(
                    x + u * width / 640,
                    H - y - v * height / 360,
                    width * (0.015 if sparse else 0.0046),
                )
        c.setFillColor(HexColor(color))
        c.setStrokeColor(HexColor("#122F37"))
        c.setLineWidth(0.7 if sparse else 0)
        c.drawPath(path, stroke=int(sparse), fill=1, fillMode=1)
    c.restoreState()


label(44, 64, "Mapping fixed and moving pouches with MASt3R", 48, "B")
label(1555, 60, "OpenArm  /  Isaac Sim 4.5", 21, "H", teal, "right")
label(
    45,
    104,
    "Our Temporal MASt3R map led at the carried pouch’s new position (68.6% coverage). BGK led under heavy shelf occlusion (99.9%).",
    22,
    "S",
    muted,
    limit=1510,
)
rule(44, 128, 1556, ink, 1.8)
X = [320, 433, 538, 649]
right = 710
label(44, 176, "Results by method", 29, "B")
for x, name in zip(X, names):
    label(x, 214, name, 17, "H", teal if name == "Ours" else ink, "center")
label(44, 214, "Measure", 17, "H")
rule(44, 226, right, ink, 1.4)


def vals(stratum, metric):
    if stratum == "m":
        return [dyn.loc[(75, metric, m), "mean"] for m in methods]
    return [stat.loc[(stratum, m), metric] for m in methods]


def row(y, left, values, lower=False):
    best = (min if lower else max)(values)
    label(44, y, left, 18.2, "T", limit=214)
    for x, val in zip(X, values):
        label(x, y, pct(val), 20, "B" if pct(val) == pct(best) else "T", ink, "center")


def section(y, s):
    label(44, y, s, 18, "H", teal, limit=665)


section(257, "Fixed pouch on the shelf")
row(290, "Light (under 10%)", vals("low", "coverage"))
row(324, "Partial (10% to <50%)", vals("partial", "coverage"))
row(358, "Heavy (50% or more)", vals("strong", "coverage"))
row(392, "Heavy, equal point count", vals("strong", "matched"))
row(426, "Heavy, stock surface F1", vals("strong", "stock_f1"))
rule(44, 442, right)
section(474, "Carried pouch after at least 75 mm of motion")
row(507, "New position", vals("m", "new_support"))
row(541, "Old position (lower is better)", vals("m", "old_support"), True)
row(575, "Position score", vals("m", "location_score"))
rule(44, 593, right, ink, 1.4)
label(44, 627, "How to read the comparison", 23, "B")
for i, line in enumerate(
    [
        "All methods use the same RGB pairs. The per-update map has no memory.",
        "Coverage is the share of surface samples within 12.5 mm of a mapped point.",
        "Stock F1 combines precision and recall across three stationary pouches.",
        "The position score gives equal weight to covering the new position",
        "and leaving the old position clear. The motion test was exploratory.",
        "Bold values lead each row. These scores do not establish safe stopping.",
    ]
):
    label(44, 657 + 24 * i, line, 17.6, "S", muted, limit=667)
left = 750
total = 806
gap = 6
wid = (total - gap * 4) / 5
ht = wid * 360 / 640
label(left, 176, "Matched chest-camera frames", 29, "B")
marker(1290, 168, 6.5, hit)
label(1304, 174, "Supported", 16.5, "S", muted)
marker(1427, 168, 6.5, miss)
label(1441, 174, "Missing", 16.5, "S", muted)
for i, name in enumerate(["Input RGB", *names]):
    label(
        left + i * (wid + gap) + wid / 2,
        214,
        name,
        17,
        "H",
        teal if name == "Ours" else ink,
        "center",
    )
rule(left, 226, 1556, ink, 1.4)
for r, (case, desc) in enumerate(
    zip(
        cases,
        ["Light occlusion", "Partial occlusion", "Heavy occlusion", "Largest gap", "New position"],
    )
):
    y = 237 + r * 111
    info = case["sets"][0]
    for j, key in enumerate([None, *methods]):
        x = left + j * (wid + gap)
        panel(case, info, key, x, y, wid)
        label(
            x + wid / 2,
            y + ht + 17,
            desc if not j else pct(case[key]),
            15.5,
            "H" if not j else "S",
            ink if not j else muted,
            "center",
        )
rule(44, 797, 1556, ink, 1.4)
label(44, 823, "80 recorded visits", 16, "H")
label(
    204,
    823,
    "9,620 updates. Heavy occlusion affected 3,176 updates in 70 visits. The motion test used 4,195 pairs in 74 visits. Each visit has equal weight.",
    16,
    "S",
    muted,
    limit=1350,
)
label(
    44,
    848,
    "Rows on the right show individual frames. Markers project the reference samples, including those behind the moving pouch. Attempt 44 shows the largest gap between Temporal and BGK.",
    16,
    "S",
    muted,
    limit=1508,
)
label(44, 874, "Sources", 15.5, "H")
label(
    113,
    874,
    "OpenArm paired replay, 16 December 2026. OctoMap 1.9.7 (Hornung et al., 2013). BGK uses our grid implementation of Doherty et al. (2017).",
    15.5,
    "S",
    muted,
)
c.linkURL("https://doi.org/10.1007/s10514-012-9321-0", (398, 21, 715, 43), relative=0, thickness=0)
c.linkURL("https://doi.org/10.1109/ICRA.2017.7989356", (720, 21, 1094, 43), relative=0, thickness=0)
c.showPage()
c.save()

# A second, self-contained plate uses only the common movement cohort.
joint = pd.read_csv(root / "analysis/joint_summary.csv").set_index(["stratum", "method"])
effects = pd.read_csv(root / "analysis/joint_paired.csv").set_index(
    ["stratum", "metric", "baseline"]
)
all_moves = joint.loc["all"].loc[methods]
assert all_moves.updates.eq(4195).all() and all_moves.visits.eq(74).all()
assert all_moves.new_support.idxmax() == "temporal" and all_moves.both50.idxmax() == "octomap"
gain = effects.loc[("all", "both50", "single")]
case = next(v for v in cases if v["example"] == "joint")
c = canvas.Canvas(str(root / "OpenArm_Method_Comparison.pdf"), pagesize=(W, H), pageCompression=1)
c.setTitle("OpenArm | Coverage of the carried pouch and the shelf stock")
c.setAuthor("OpenArm shelf study")
label(44, 61, "Temporal MASt3R covers more of the pouch in transit", 46, "B")
label(1556, 58, "OpenArm  /  Isaac Sim 4.5", 20, "H", teal, "right")
label(
    45,
    99,
    "After a move of at least 75 mm, our map covered 68.62% of the pouch’s new position, 2.71 percentage points above the next best method.",
    22,
    "S",
    muted,
    limit=1511,
)
rule(44, 121, 1556, ink, 1.5)

label(44, 161, "Where Temporal MASt3R leads", 29, "B")
label(44, 196, "Measure", 18, "H")
centers = [376, 518, 637, 759]
for x, name in zip(centers, names):
    label(x, 196, name, 18, "H", teal if name == "Ours" else ink, "center")
rule(44, 208, 821, ink, 1.1)
for i, (title, values) in enumerate(
    [
        ("Carried pouch at new position", all_moves.new_support),
        ("Fixed pouch on shelf", all_moves.coverage),
        ("Both pouches at ≥50% coverage", all_moves.both50),
        ("Old position (lower is better)", dyn.loc[(75, "old_support")].loc[methods, "mean"]),
    ]
):
    y = 238 + 35 * i
    label(44, y, title, 19.5, "T", limit=275)
    winner = values.idxmin() if i == 3 else values.idxmax()
    for x, key in zip(centers, methods):
        label(
            x,
            y,
            f"{values[key]:.2%}",
            21,
            "B" if key == winner else "T",
            teal if key == "temporal" and i == 0 else ink,
            "center",
        )
rule(44, 358, 821, ink, 1.1)
label(
    44,
    383,
    "All four maps use the same 4,195 updates from 74 visits. Each visit has equal weight.",
    17.5,
    "S",
    muted,
    limit=780,
)

label(877, 161, "What OpenArm gains during placement", 29, "B")
label(
    877,
    216,
    f"{all_moves.both50['single']:.2%} to {all_moves.both50['temporal']:.2%}",
    45,
    "B",
    teal,
)
label(
    877,
    247,
    "of updates supported at least half the samples on both targets.",
    20.5,
    "H",
    ink,
    limit=685,
)
for j, sentence in enumerate(
    [
        "Compared with using only the current image pair, temporal memory",
        "more often preserves a 3D reference for comparing the carried pouch",
        "with the stock behind it. OctoMap led this two-pouch test at 60.67%.",
    ]
):
    label(877, 281 + 27 * j, sentence, 20, "S", muted, limit=678)
label(
    877,
    379,
    f"Gain over the per-update map    +{gain.delta * 100:.2f} percentage points    (95% CI  {gain.lower * 100:.2f} to {gain.upper * 100:.2f})",
    16.8,
    "H",
    teal,
    limit=680,
)
rule(44, 401, 1556, soft, 1.1)

label(44, 438, "Both targets in the same chest-camera frame", 27, "B")
label(696, 437, f"Attempt {case['attempt']}   /   One example", 17, "S", muted)
marker(1152, 431, 7, hit)
label(1167, 437, "Supported in 3D", 17.5, "S", muted)
marker(1355, 431, 7, miss)
label(1370, 437, "Missing support", 17.5, "S", muted)
left, gap = 220, 9
width = (1556 - left - 4 * gap) / 5
for j, name in enumerate(["Input RGB", *names]):
    label(
        left + j * (width + gap) + width / 2,
        472,
        name,
        18.5,
        "H",
        teal if name == "Ours" else ink,
        "center",
    )
for i, (head, desc) in enumerate(
    [("Carried pouch", "New position"), ("Shelf pouch", "Behind the bag")]
):
    y = 483 + i * 164
    info = case["sets"][i]
    assert all(u >= 0 for u, v in info["uv"][0])
    label(44, y + 51, head, 22, "B")
    label(44, y + 78, desc, 17.5, "S", muted)
    label(44, y + 101, f"{len(info['single']):,} samples", 17.5, "S", muted)
    for j, key in enumerate([None, *methods]):
        x = left + j * (width + gap)
        panel(case, info, key, x, y, width)
        if key:
            # The dark backing keeps the in-frame measurement legible.
            c.setFillColor(HexColor("#102739"))
            c.rect(x, H - y - 27, 77, 27, fill=1, stroke=0)
            label(
                x + 38.5,
                y + 20,
                f"{sum(info[key]) / len(info[key]):.1%}",
                16.5,
                "H",
                "#FFFFFF",
                "center",
            )
rule(44, 805, 1556, ink, 1.3)
label(
    44,
    832,
    "A sample has 3D support if a mapped point lies within 12.5 mm. The markers project simulated reference points, including points hidden by the carried pouch.",
    16.7,
    "S",
    muted,
    limit=1512,
)
label(
    44,
    858,
    "This exploratory replay measures geometry available for placement. It does not measure grasp success or collision avoidance. The 95% interval uses paired visit resampling.",
    16.7,
    "S",
    muted,
    limit=1512,
)
label(
    44,
    884,
    "OpenArm shelf recordings   /   16 December 2026     •     OctoMap 1.9.7 (Hornung et al., 2013)     •     Grid implementation of BGK (Doherty et al., 2017)",
    15.2,
    "S",
    muted,
    limit=1512,
)
c.showPage()
c.save()
