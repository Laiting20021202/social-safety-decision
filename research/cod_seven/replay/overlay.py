"""Seven-stage lower third for the unfolded laminate replay."""

import itertools
from bisect import bisect_right
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_TEXT = (
    ("空爪抬手", "左臂保持七步觀測姿勢，右爪轉向取料點"),
    ("右側夾取", "從右側伸入，夾住原袋內側 23 mm 處"),
    ("試提確認", "上提 20 mm，袋底實際離台 16.9 mm"),
    ("繼續抬升", "向上再提 123 mm，保持手腕角度"),
    ("移到架前", "前移 135 mm、往左 168 mm，正面朝外"),
    ("入槽鬆爪", "袋底進入兩片擋板間，離架面約 28 mm 放開"),
    ("側退收手", "沿袋面向右退 71 mm，避免勾住袋口"),
    ("空手回位", "確認退爪後袋子仍站穩"),
    ("放手後", "袋底落在原架面，整袋前傾 12.2°、偏航 0.8°"),
)


def _font(style, size):
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-" + style + ".ttc", size, index=3
    )


_HEAD = _font("Bold", 30)
_DETAIL = _font("Medium", 23)
_NOTE = _font("Regular", 19)
_NUM = ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-Bold.ttf", 30)
_DEN = ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-Regular.ttf", 22)
_TIME = ImageFont.truetype("/usr/share/fonts/truetype/lato/Lato-Bold.ttf", 22)
_INK, _SUB, _DIM, _AQUA = "#f4f8fb", "#dce6eb", "#afbfca", "#67ebc5"


def _write(draw, x, text, font, color, right=False):
    a, b, c, d = draw.textbbox((0, 0), text, font=font)
    draw.text((x - (c if right else a), 42 - (b + d) // 2), text, fill=color, font=font)
    return (x - (c - a)) if right else (x + c - a)


@lru_cache(None)
def _base(k, line, end):
    im = Image.new("RGB", (1440, 80), "#101d29")
    d = ImageDraw.Draw(im)
    head, detail = _TEXT[line]
    _write(d, 32, f"{k + 1:02}", _NUM, _AQUA)
    _write(d, 77, "/  07", _DEN, _DIM)
    d.rectangle((141, 27, 142, 57), fill="#3e505d")
    h = _write(d, 169, head, _HEAD, _INK)
    e = _write(d, h + 27, detail, _DETAIL, _SUB)
    x = _write(d, 1197, "Isaac Sim 4.5  ·  七段軟袋  ·  模擬重播", _NOTE, _DIM, True)
    assert e + 36 < x
    d.rectangle((1220, 29, 1221, 55), fill="#3e505d")
    _write(d, 1407, f"/ 00:{end:04.1f}", _TIME, _DIM, True)
    return im


def compose(rgb, t, plan):
    """Return a new 1440 by 810 RGB frame, preserving the upper 730 rows exactly."""
    events = plan["events"]
    end = float(events["end"])
    clear = events["retreat"] + plan["segments"][2]["spans"]["clear"]
    bounds = (
        0.0,
        plan["segments"][0]["spans"]["approach"],
        events["lift"],
        events["rise"],
        events["carry"],
        events["lower"],
        events["retreat"],
        end,
    )
    t = min(max(float(t), 0.0), end)
    k = min(6, bisect_right(bounds, t) - 1)
    line = 8 if t >= end - 2.0 else 7 if t >= clear else k
    strip = _base(k, line, end).copy()
    d = ImageDraw.Draw(strip)
    _write(d, 1311, f"00:{t:04.1f}", _TIME, _INK, True)
    for i, (a, b) in enumerate(itertools.pairwise(bounds)):
        x = round(1440 * a / end) + (3 if i else 0)
        y = round(1440 * b / end) - (3 if i < 6 else 0)
        d.rectangle((x, 0, y - 1, 4), fill="#415767")
        stop = x + round((y - x) * min(1.0, max(0.0, (t - a) / (b - a))))
        if stop > x:
            d.rectangle((x, 0, stop - 1, 4), fill=_AQUA)
    out = np.array(rgb, copy=True)
    out[-80:] = np.asarray(strip)
    return out
