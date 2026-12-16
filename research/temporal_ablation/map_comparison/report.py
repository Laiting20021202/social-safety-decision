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
dyn = pd.read_csv(root / "analysis/motion_summary.csv").set_index(
    ["threshold_mm", "metric", "method"]
)
cases = json.loads((root / "panels/examples.json").read_text())
methods = ["single", "octomap", "bgk", "temporal"]
names = ["Per update", "OctoMap", "BGK", "Ours"]
W, H = 1600, 900
c = canvas.Canvas(str(root / "OpenArm_Method_Comparison.pdf"), pagesize=(W, H), pageCompression=1)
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
    coords = info["uv"][0]
    for j, key in enumerate([None, *methods]):
        x = left + j * (wid + gap)
        c.drawImage(str(root / "panels" / (case["example"] + "-0.jpg")), x, H - y - ht, wid, ht)
        if j:
            c.saveState()
            for flag, color in ((0, miss), (1, hit)):
                path = c.beginPath()
                rad = 0.73 if r != 4 else 2.35
                for (u, v), value in zip(coords, info[key]):
                    if value == flag and u >= 0:
                        path.circle(x + u * wid / 640, H - y - v * ht / 360, rad)
                c.setFillColor(HexColor(color))
                c.setStrokeColor(HexColor("#122F37"))
                c.setLineWidth(0.0 if r != 4 else 0.68)
                c.drawPath(path, stroke=int(r == 4), fill=1, fillMode=1)
            c.restoreState()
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
