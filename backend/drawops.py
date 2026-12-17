"""Tools the brain makes for itself: a name, a few parameters and a list of drawing steps
("ops") from a fixed set, kept in backend/tools.json and run on the photo by name. A tool
of kind "python" holds code instead; it is kept here (parsed, never run) and runs only in
the browser's Python cage (cage.py).

A tool holds no code. Each op is one of the kinds below, every value is checked and limited
when the tool is saved and again when it runs, and anything unknown is refused with words the
model can act on (so it fixes its own mistakes). The brain cannot see the photo; it places
things either on the whole picture or around the person's face:

    anchor "image": x and y from 0 to 1 across the picture's width and height; sizes are
                    shares of its shorter side.
    anchor "face":  x and y in face boxes from the face's top left corner (0..1 across the
                    face, 1.5 is half a face to its right, -1 a face above it); sizes are
                    shares of the face's height.

Ops (fields in brackets are optional):
    shape    kind ellipse|rect|round_rect: box [x0, y0, x1, y1]; kind polygon: points [[x, y], ...]
             [fill] [outline] [width]
    line     points [[x, y], ...] [colour] [width]
    text     text (may use {param}) box [x0, y0, x1, y1] [colour] [outline] [font anton|bangers|bebas]
             [align center|left|right] [upper true|false]
    adjust   [brightness] [contrast] [saturation] [sharpness]   (1 = as is, 0..3)
    blur     radius (0..0.05) [box]
    tint     colour [amount 0..1]
    effect   look (one of effects.LOOKS) [strength 1..10]
    flip     axis h|v
    rotate   degrees (-180..180)
    crop     box (anchor image)
    pad      size (0..0.3) [colour]
    noise    amount (0..60)
    vignette amount (0..1)
    bubble   kind speech|thought box [x0, y0, x1, y1] [tail [x, y]: where it points, e.g. the mouth]
             [fill] [outline] [width]; put a text op inside its box for the words
    pixelate box [size (0.003..0.2)]   (a censor: big squares over the box)
    gradient [colour] [to] [amount 0..1] [direction down|up|left|right|center]
    filter   kind grayscale|invert|posterize|sepia|edges|emboss [amount 0..1] [box]
    copy     box (the part to copy) to [x, y] (its new top left) [scale 0.1..4] [flip true|false]
More: shape kind star (box, [tips 3..12]); line [arrow true] (a head at its end); text
[angle -90..90] [shadow true].

Colours: white black red green blue yellow orange pink purple grey brown transparent, or
"#rgb", "#rrggbb", "#rrggbbaa" (the last two digits: how opaque).
"""

from __future__ import annotations

import math
import os
import re
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

import effects
import store

MAX_TOOLS = 50
MAX_OPS = 40
MAX_POINTS = 32
MAX_PARAMS = 5
MAX_TEXT = 200
NAMES = re.compile(r"^[a-z][a-z0-9_]{0,19}$")
HERE = os.path.dirname(os.path.abspath(__file__))
FONTS_DIR = os.path.join(HERE, "..", "src", "meme-app", "fonts")
FONTS = {"anton": "Anton-Regular.ttf", "bangers": "Bangers-Regular.ttf", "bebas": "BebasNeue-Regular.ttf"}
COLOURS = {
    "white": (255, 255, 255, 255), "black": (0, 0, 0, 255), "red": (230, 30, 40, 255), "green": (40, 170, 60, 255),
    "blue": (40, 90, 220, 255), "yellow": (255, 215, 0, 255), "orange": (255, 140, 0, 255), "pink": (255, 120, 180, 255),
    "purple": (140, 60, 200, 255), "grey": (128, 128, 128, 255), "gray": (128, 128, 128, 255), "brown": (120, 70, 30, 255),
    "transparent": (0, 0, 0, 0),
}
KINDS = {"shape", "line", "text", "adjust", "blur", "tint", "effect", "flip", "rotate", "crop", "pad", "noise", "vignette",
         "bubble", "pixelate", "gradient", "filter", "copy"}
FILTERS = ("grayscale", "invert", "posterize", "sepia", "edges", "emboss")
DIRECTIONS = ("down", "up", "left", "right", "center")
COORD = (-5.0, 6.0)


class ToolError(ValueError):
    """What is wrong with a tool, in words the model (and the user) can act on."""


def colour(value: Any, where: str) -> tuple[int, int, int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 4 and all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        return tuple(max(0, min(255, v)) for v in value)  # type: ignore[return-value]
    text = str(value).strip().lower()
    if text in COLOURS:
        return COLOURS[text]
    m = re.fullmatch(r"#([0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{8})", text)
    if not m:
        raise ToolError(f"{where}: colour must be a name ({', '.join(sorted(COLOURS))}) or #rrggbb")
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) == 6:
        h += "ff"
    return tuple(int(h[i:i + 2], 16) for i in range(0, 8, 2))  # type: ignore[return-value]


def _number(value: Any, where: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        try:
            value = float(str(value))
        except ValueError:
            raise ToolError(f"{where} must be a number") from None
    if value != value:  # NaN
        raise ToolError(f"{where} must be a number")
    return max(lo, min(hi, float(value)))


def _box(value: Any, where: str) -> list[float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ToolError(f"{where}: box must be [x0, y0, x1, y1]")
    x0, y0, x1, y1 = (_number(v, where, *COORD) for v in value)
    if x1 <= x0 or y1 <= y0:
        raise ToolError(f"{where}: box must have x1 > x0 and y1 > y0")
    return [x0, y0, x1, y1]


def _points(value: Any, where: str, least: int) -> list[list[float]]:
    if not isinstance(value, list) or not least <= len(value) <= MAX_POINTS:
        raise ToolError(f"{where}: points must be a list of {least} to {MAX_POINTS} [x, y] pairs")
    out = []
    for p in value:
        if not isinstance(p, list) or len(p) != 2:
            raise ToolError(f"{where}: each point must be [x, y]")
        out.append([_number(p[0], where, *COORD), _number(p[1], where, *COORD)])
    return out


def _op(op: Any, n: int, params: set[str]) -> dict[str, Any]:
    where = f"op {n}"
    if not isinstance(op, dict):
        raise ToolError(f"{where} must be an object")
    kind = op.get("op")
    if kind not in KINDS:
        raise ToolError(f"{where}: op must be one of {sorted(KINDS)}")
    out: dict[str, Any] = {"op": kind}
    anchor = op.get("anchor", "image")
    if anchor not in ("image", "face"):
        raise ToolError(f"{where}: anchor must be image or face")
    if kind in ("shape", "line", "text", "blur", "bubble", "pixelate", "filter", "copy"):
        out["anchor"] = anchor
    if kind == "shape":
        shape = op.get("kind")
        if shape in ("ellipse", "rect", "round_rect"):
            out["box"] = _box(op.get("box"), where)
        elif shape in ("polygon", "triangle"):
            out["points"] = _points(op.get("points"), where, 3)
            shape = "polygon"
        elif shape == "star":
            out["box"] = _box(op.get("box"), where)
            out["tips"] = int(_number(op.get("tips", 5), where, 3, 12))
        else:
            raise ToolError(f"{where}: kind must be ellipse, rect, round_rect, star or polygon")
        out["kind"] = shape
        if op.get("fill") is None and op.get("outline") is None:
            raise ToolError(f"{where}: give fill or outline")
        for key in ("fill", "outline"):
            if op.get(key) is not None:
                out[key] = list(colour(op[key], where))
        out["width"] = _number(op.get("width", 0.01), where, 0, 0.1)
    elif kind == "line":
        out["points"] = _points(op.get("points"), where, 2)
        out["colour"] = list(colour(op.get("colour", "black"), where))
        out["width"] = _number(op.get("width", 0.01), where, 0.001, 0.1)
        out["arrow"] = bool(op.get("arrow", False))
    elif kind == "text":
        text = str(op.get("text", "")).strip()[:MAX_TEXT]
        if not text:
            raise ToolError(f"{where}: text is empty")
        for name in re.findall(r"\{([^}]*)\}", text):
            if name not in params:
                raise ToolError(f"{where}: {{{name}}} is not one of the tool's params {sorted(params)}")
        out["text"] = text
        out["box"] = _box(op.get("box"), where)
        out["colour"] = list(colour(op.get("colour", "white"), where))
        out["outline"] = list(colour(op.get("outline", "black"), where))
        font = op.get("font", "anton")
        if font not in FONTS:
            raise ToolError(f"{where}: font must be one of {sorted(FONTS)}")
        out["font"] = font
        align = op.get("align", "center")
        if align not in ("center", "left", "right"):
            raise ToolError(f"{where}: align must be center, left or right")
        out["align"] = align
        out["upper"] = bool(op.get("upper", False))
        out["angle"] = _number(op.get("angle", 0), where, -90, 90)
        out["shadow"] = bool(op.get("shadow", False))
    elif kind == "adjust":
        for key in ("brightness", "contrast", "saturation", "sharpness"):
            if op.get(key) is not None:
                out[key] = _number(op[key], where, 0, 3)
        if len(out) == 1:
            raise ToolError(f"{where}: give brightness, contrast, saturation or sharpness")
    elif kind == "blur":
        out["radius"] = _number(op.get("radius", 0.01), where, 0, 0.05)
        if op.get("box") is not None:
            out["box"] = _box(op["box"], where)
    elif kind == "tint":
        out["colour"] = list(colour(op.get("colour"), where))
        out["amount"] = _number(op.get("amount", 0.3), where, 0, 1)
    elif kind == "effect":
        if op.get("look") not in effects.LOOKS:
            raise ToolError(f"{where}: look must be one of {sorted(effects.LOOKS)}")
        out["look"] = op["look"]
        out["strength"] = int(_number(op.get("strength", 6), where, 1, 10))
    elif kind == "flip":
        if op.get("axis", "h") not in ("h", "v"):
            raise ToolError(f"{where}: axis must be h or v")
        out["axis"] = op.get("axis", "h")
    elif kind == "rotate":
        out["degrees"] = _number(op.get("degrees"), where, -180, 180)
    elif kind == "crop":
        box = _box(op.get("box"), where)
        out["box"] = [max(0.0, min(1.0, v)) for v in box]
        if out["box"][2] - out["box"][0] < 0.05 or out["box"][3] - out["box"][1] < 0.05:
            raise ToolError(f"{where}: the crop is too small")
    elif kind == "pad":
        out["size"] = _number(op.get("size", 0.05), where, 0, 0.3)
        out["colour"] = list(colour(op.get("colour", "white"), where))
    elif kind == "noise":
        out["amount"] = _number(op.get("amount", 15), where, 0, 60)
    elif kind == "vignette":
        out["amount"] = _number(op.get("amount", 0.4), where, 0, 1)
    elif kind == "bubble":
        if op.get("kind", "speech") not in ("speech", "thought"):
            raise ToolError(f"{where}: kind must be speech or thought")
        out["kind"] = op.get("kind", "speech")
        out["box"] = _box(op.get("box"), where)
        tail = op.get("tail")
        if tail is not None:
            out["tail"] = _points([tail], where, 1)[0]
        out["fill"] = list(colour(op.get("fill", "white"), where))
        out["outline"] = list(colour(op.get("outline", "black"), where))
        out["width"] = _number(op.get("width", 0.008), where, 0, 0.1)
    elif kind == "pixelate":
        out["box"] = _box(op.get("box"), where)
        out["size"] = _number(op.get("size", 0.03), where, 0.003, 0.2)
    elif kind == "gradient":
        out["colour"] = list(colour(op.get("colour", "black"), where))
        out["to"] = list(colour(op.get("to", "transparent"), where))
        out["amount"] = _number(op.get("amount", 0.6), where, 0, 1)
        if op.get("direction", "down") not in DIRECTIONS:
            raise ToolError(f"{where}: direction must be one of {list(DIRECTIONS)}")
        out["direction"] = op.get("direction", "down")
    elif kind == "filter":
        if op.get("kind") not in FILTERS:
            raise ToolError(f"{where}: kind must be one of {list(FILTERS)}")
        out["kind"] = op["kind"]
        out["amount"] = _number(op.get("amount", 1), where, 0, 1)
        if op.get("box") is not None:
            out["box"] = _box(op["box"], where)
    elif kind == "copy":
        out["box"] = _box(op.get("box"), where)
        out["to"] = _points([op.get("to")], where, 1)[0]
        out["scale"] = _number(op.get("scale", 1), where, 0.1, 4)
        out["flip"] = bool(op.get("flip", False))
    return out


def checked(tool: Any) -> dict[str, Any]:
    """`tool` with every value checked and limited, or ToolError saying what is wrong."""
    if not isinstance(tool, dict):
        raise ToolError("a tool must be an object")
    name = " ".join(str(tool.get("name", "")).split())[:40]
    if len(name) < 2:
        raise ToolError("give the tool a name")
    params_in = tool.get("params") or []
    if not isinstance(params_in, list) or len(params_in) > MAX_PARAMS:
        raise ToolError(f"params must be a list of at most {MAX_PARAMS}")
    params = []
    for p in params_in:
        if not isinstance(p, dict) or not NAMES.match(str(p.get("name", ""))):
            raise ToolError("each param needs a name of lowercase letters, digits and _ (e.g. text)")
        params.append({"name": p["name"], "description": str(p.get("description", ""))[:120],
                       "default": str(p.get("default", ""))[:MAX_TEXT]})
    description = " ".join(str(tool.get("description", "")).split())[:300]
    if tool.get("kind") == "python":
        import cage

        code = str(tool.get("code", "")).replace("\r\n", "\n")
        wrong = cage.check_code(code)
        if wrong:
            raise ToolError(wrong)
        return {"name": name, "description": description, "params": params, "kind": "python", "code": code}
    ops_in = tool.get("ops")
    if not isinstance(ops_in, list) or not 1 <= len(ops_in) <= MAX_OPS:
        raise ToolError(f"ops must be a list of 1 to {MAX_OPS} steps")
    names = {p["name"] for p in params}
    ops = [_op(op, n, names) for n, op in enumerate(ops_in, 1)]
    return {"name": name, "description": description, "params": params, "ops": ops}


def uses_face(tool: dict[str, Any]) -> bool:
    return tool.get("kind") == "python" or any(op.get("anchor") == "face" for op in tool["ops"])


# Running


def _font(name: str, size: int) -> Any:
    try:
        return ImageFont.truetype(os.path.join(FONTS_DIR, FONTS[name]), max(6, size))
    except OSError:
        return ImageFont.load_default()


def _wrap(draw: Any, text: str, font: Any, width: float) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        words, line = paragraph.split(), ""
        for word in words:
            trial = (line + " " + word).strip()
            if line and draw.textlength(trial, font=font) > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


class _Place:
    """Turns an op's numbers into pixels on a picture of `size`, for its anchor."""

    def __init__(self, size: tuple[int, int], face: dict[str, Any] | None):
        self.w, self.h = size
        self.face = face

    def point(self, x: float, y: float, anchor: str) -> tuple[float, float]:
        if anchor == "face":
            f = self._face()
            return f["x"] + x * f["w"], f["y"] + y * f["h"]
        return x * self.w, y * self.h

    def box(self, box: list[float], anchor: str) -> tuple[float, float, float, float]:
        x0, y0 = self.point(box[0], box[1], anchor)
        x1, y1 = self.point(box[2], box[3], anchor)
        return x0, y0, x1, y1

    def size(self, share: float, anchor: str) -> float:
        return share * (self._face()["h"] if anchor == "face" else min(self.w, self.h))

    def _face(self) -> dict[str, Any]:
        if not self.face:
            raise ToolError("bu araç bir yüze göre çiziyor ama fotoğrafta yüz bulunamadı")
        return self.face


def _text(img: Image.Image, op: dict[str, Any], place: _Place, values: dict[str, str]) -> Image.Image:
    text = re.sub(r"\{([^}]*)\}", lambda m: values.get(m.group(1), ""), op["text"]).strip()
    if not text:
        return img
    if op["upper"]:
        text = effects.tr_upper(text)
    x0, y0, x1, y1 = place.box(op["box"], op["anchor"])
    w, h = max(4.0, x1 - x0), max(4.0, y1 - y0)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    lo, hi, best = 6, max(8, int(h)), None
    while lo <= hi:  # the biggest size whose wrapped lines fit the box
        size = (lo + hi) // 2
        font = _font(op["font"], size)
        lines = _wrap(draw, text, font, w)
        tall = size * 1.15 * len(lines)
        if tall <= h and all(draw.textlength(ln, font=font) <= w for ln in lines):
            best, lo = (size, font, lines), size + 1
        else:
            hi = size - 1
    size, font, lines = best or (6, _font(op["font"], 6), _wrap(draw, text, _font(op["font"], 6), w))
    stroke = max(1, round(size / 14)) if op["outline"][3] else 0
    passes = [(max(2, round(size / 12)), (0, 0, 0, 150))] if op.get("shadow") else []
    for shift, shade in passes + [(0, None)]:
        y = y0 + (h - size * 1.15 * len(lines)) / 2 + shift
        for ln in lines:
            lw = draw.textlength(ln, font=font)
            x = (x0 if op["align"] == "left" else x1 - lw if op["align"] == "right" else x0 + (w - lw) / 2) + shift
            draw.text((x, y), ln, font=font, fill=shade or tuple(op["colour"]), stroke_width=stroke,
                      stroke_fill=shade or tuple(op["outline"]))
            y += size * 1.15
    if op.get("angle"):
        layer = layer.rotate(op["angle"], resample=Image.BICUBIC, center=((x0 + x1) / 2, (y0 + y1) / 2))
    return Image.alpha_composite(img, layer)


def _bubble(img: Image.Image, op: dict[str, Any], place: _Place) -> Image.Image:
    """A speech bubble (an oval with a pointed tail to `tail`) or a thought bubble (a cloud
    with small circles towards `tail`)."""
    x0, y0, x1, y1 = place.box(op["box"], op["anchor"])
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    width = max(1, round(place.size(op["width"], op["anchor"]))) if op["outline"][3] else 0
    fill, line = tuple(op["fill"]), tuple(op["outline"])
    shapes: list[tuple[str, Any]] = []
    if op["kind"] == "speech":
        shapes.append(("ellipse", (x0, y0, x1, y1)))
        if "tail" in op:
            tx, ty = place.point(*op["tail"], op["anchor"])
            angle = math.atan2(ty - cy, tx - cx)
            base = [(cx + rx * 0.8 * math.cos(angle + d), cy + ry * 0.8 * math.sin(angle + d)) for d in (0.25, -0.25)]
            shapes.append(("polygon", [base[0], (tx, ty), base[1]]))
    else:
        for i in range(9):  # bumps round the edge make the cloud
            a = 2 * math.pi * i / 9
            bx, by, r = cx + rx * 0.78 * math.cos(a), cy + ry * 0.72 * math.sin(a), min(rx, ry) * 0.42
            shapes.append(("ellipse", (bx - r * rx / min(rx, ry), by - r, bx + r * rx / min(rx, ry), by + r)))
        shapes.append(("ellipse", (cx - rx * 0.8, cy - ry * 0.75, cx + rx * 0.8, cy + ry * 0.75)))
        if "tail" in op:
            tx, ty = place.point(*op["tail"], op["anchor"])
            for t, r in ((0.55, 0.12), (0.78, 0.08), (0.95, 0.05)):
                px, py = cx + (tx - cx) * t, cy + (ty - cy) * t
                rr = min(rx, ry) * r * 2
                shapes.append(("ellipse", (px - rr, py - rr, px + rr, py + rr)))
    # The outline first, all the fills over it: the parts join without lines inside.
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for grow, colour_ in ((width, line), (0, fill)) if width else ((0, fill),):
        for kind, geo in shapes:
            if kind == "ellipse":
                a, b, c, d = geo
                draw.ellipse((a - grow, b - grow, c + grow, d + grow), fill=colour_)
            else:
                pts = geo if not grow else _spread(geo, grow)
                draw.polygon(pts, fill=colour_)
    return Image.alpha_composite(img, layer)


def _spread(points: list[tuple[float, float]], by: float) -> list[tuple[float, float]]:
    mx = sum(p[0] for p in points) / len(points)
    my = sum(p[1] for p in points) / len(points)
    out = []
    for x, y in points:
        d = math.hypot(x - mx, y - my) or 1.0
        out.append((x + (x - mx) / d * by * 1.6, y + (y - my) / d * by * 1.6))
    return out


def _pixel_box(img: Image.Image, box: tuple[float, float, float, float]) -> tuple[int, int, int, int] | None:
    x0, y0, x1, y1 = (round(v) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(img.width, x1), min(img.height, y1)
    return (x0, y0, x1, y1) if x1 - x0 >= 2 and y1 - y0 >= 2 else None


def _filtered(rgb: Image.Image, kind: str) -> Image.Image:
    if kind == "grayscale":
        return ImageOps.grayscale(rgb).convert("RGB")
    if kind == "invert":
        return ImageOps.invert(rgb)
    if kind == "posterize":
        return ImageOps.posterize(rgb, 3)
    if kind == "sepia":
        return ImageOps.colorize(ImageOps.grayscale(rgb), (40, 25, 10), (255, 235, 200))
    if kind == "edges":
        return ImageOps.invert(rgb.filter(ImageFilter.FIND_EDGES).convert("L")).convert("RGB")
    return rgb.filter(ImageFilter.EMBOSS)


def _shape(img: Image.Image, op: dict[str, Any], place: _Place) -> Image.Image:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    width = max(0, round(place.size(op.get("width", 0), op["anchor"])))
    fill = tuple(op["fill"]) if op.get("fill") else None
    outline = tuple(op["outline"]) if op.get("outline") else None
    if op["op"] == "line":
        pts = [place.point(x, y, op["anchor"]) for x, y in op["points"]]
        draw.line(pts, fill=tuple(op["colour"]), width=max(1, width), joint="curve")
        if op.get("arrow"):  # a head at the last point, along the last piece of the line
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            angle = math.atan2(y1 - y0, x1 - x0)
            size = max(6, width * 4)
            head = [(x1, y1)] + [(x1 - size * math.cos(angle + s), y1 - size * math.sin(angle + s)) for s in (0.45, -0.45)]
            draw.polygon(head, fill=tuple(op["colour"]))
    elif op["kind"] == "star":
        x0, y0, x1, y1 = place.box(op["box"], op["anchor"])
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
        n = op["tips"]
        pts = [(cx + (rx if i % 2 == 0 else rx * 0.45) * math.sin(math.pi * i / n),
                cy - (ry if i % 2 == 0 else ry * 0.45) * math.cos(math.pi * i / n)) for i in range(2 * n)]
        draw.polygon(pts, fill=fill, outline=outline, width=width if outline else 0)
    elif op["kind"] == "polygon":
        pts = [place.point(x, y, op["anchor"]) for x, y in op["points"]]
        draw.polygon(pts, fill=fill, outline=outline, width=width if outline else 0)
    else:
        box = place.box(op["box"], op["anchor"])
        if op["kind"] == "ellipse":
            draw.ellipse(box, fill=fill, outline=outline, width=width if outline else 0)
        elif op["kind"] == "rect":
            draw.rectangle(box, fill=fill, outline=outline, width=width if outline else 0)
        else:
            r = round(min(box[2] - box[0], box[3] - box[1]) * 0.2)
            draw.rounded_rectangle(box, r, fill=fill, outline=outline, width=width if outline else 0)
    return Image.alpha_composite(img, layer)


def unknown_args(tool: dict[str, Any], args: dict[str, Any]) -> list[str]:
    """The names in `args` that are not params of `tool` (they would be dropped without a
    word, and the tool run with its defaults)."""
    names = {p["name"] for p in tool.get("params") or []}
    return [str(k) for k in args if k not in names]


def run(image: Image.Image, tool: dict[str, Any], args: dict[str, Any] | None = None,
        face: dict[str, Any] | None = None) -> Image.Image:
    """`tool` (checked again here) run on `image`; `args` fill its params (their defaults
    otherwise); `face` ({x, y, w, h} in pixels) for the ops anchored to a face."""
    import numpy as np

    tool = checked(tool)
    if tool.get("kind") == "python":
        raise ToolError("bu bir Python aracı: bilgisayarda değil, tarayıcıdaki Python kafesinde çalışır")
    values = {p["name"]: str((args or {}).get(p["name"]) or p["default"])[:MAX_TEXT] for p in tool["params"]}
    img = image.convert("RGBA")
    if max(img.size) > effects.MAX_SIDE:
        img.thumbnail((effects.MAX_SIDE, effects.MAX_SIDE))
    for op in tool["ops"]:
        place = _Place(img.size, face)
        kind = op["op"]
        if kind == "text":
            img = _text(img, op, place, values)
        elif kind in ("shape", "line"):
            img = _shape(img, op, place)
        elif kind == "adjust":
            rgb, alpha = img.convert("RGB"), img.getchannel("A")
            for key, enhancer in (("brightness", ImageEnhance.Brightness), ("contrast", ImageEnhance.Contrast),
                                  ("saturation", ImageEnhance.Color), ("sharpness", ImageEnhance.Sharpness)):
                if key in op:
                    rgb = enhancer(rgb).enhance(op[key])
            img = rgb.convert("RGBA")
            img.putalpha(alpha)
        elif kind == "blur":
            radius = place.size(op["radius"], op["anchor"])
            blurred = img.filter(ImageFilter.GaussianBlur(radius))
            if "box" in op:
                mask = Image.new("L", img.size, 0)
                ImageDraw.Draw(mask).rectangle(place.box(op["box"], op["anchor"]), fill=255)
                img = Image.composite(blurred, img, mask)
            else:
                img = blurred
        elif kind == "tint":
            layer = Image.new("RGBA", img.size, tuple(op["colour"][:3]) + (round(255 * op["amount"] * op["colour"][3] / 255),))
            img = Image.alpha_composite(img, layer)
        elif kind == "effect":
            img = effects.look(img.convert("RGB"), op["look"], op["strength"]).convert("RGBA")
        elif kind == "flip":
            img = ImageOps.mirror(img) if op["axis"] == "h" else ImageOps.flip(img)
            if face and op["axis"] == "h":
                face = {**face, "x": img.width - face["x"] - face["w"]}
            elif face:
                face = {**face, "y": img.height - face["y"] - face["h"]}
        elif kind == "rotate":
            img = img.convert("RGB").rotate(op["degrees"], resample=Image.BICUBIC, fillcolor=(0, 0, 0)).convert("RGBA")
            face = None if op["degrees"] else face
        elif kind == "crop":
            x0, y0, x1, y1 = op["box"]
            box = (round(x0 * img.width), round(y0 * img.height), round(x1 * img.width), round(y1 * img.height))
            img = img.crop(box)
            if face:
                face = {**face, "x": face["x"] - box[0], "y": face["y"] - box[1]}
        elif kind == "pad":
            p = round(op["size"] * min(img.size))
            out = Image.new("RGBA", (img.width + 2 * p, img.height + 2 * p), tuple(op["colour"]))
            out.alpha_composite(img, (p, p))
            img = out
            if face:
                face = {**face, "x": face["x"] + p, "y": face["y"] + p}
        elif kind == "noise":
            a = np.asarray(img, dtype=np.float32)
            rng = np.random.default_rng(img.width * 7919 + img.height)
            a[..., :3] += rng.normal(0, op["amount"], a.shape[:2])[..., None]
            img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
        elif kind == "bubble":
            img = _bubble(img, op, place)
        elif kind == "pixelate":
            box = _pixel_box(img, place.box(op["box"], op["anchor"]))
            if box:
                part = img.crop(box)
                cell = max(2, round(place.size(op["size"], op["anchor"])))
                small = part.resize((max(1, part.width // cell), max(1, part.height // cell)), Image.BILINEAR)
                img.paste(small.resize(part.size, Image.NEAREST), box[:2])
        elif kind == "gradient":
            ramp = {"down": np.linspace(0, 1, img.height)[:, None] * np.ones((1, img.width)),
                    "up": np.linspace(1, 0, img.height)[:, None] * np.ones((1, img.width)),
                    "right": np.ones((img.height, 1)) * np.linspace(0, 1, img.width)[None, :],
                    "left": np.ones((img.height, 1)) * np.linspace(1, 0, img.width)[None, :]}.get(op["direction"])
            if ramp is None:  # center: from the middle out
                yy, xx = np.mgrid[0:img.height, 0:img.width]
                ramp = np.clip(np.hypot((xx - img.width / 2) / (img.width / 2), (yy - img.height / 2) / (img.height / 2)) / 1.2, 0, 1)
            a = np.asarray(op["colour"], np.float32)
            b = np.asarray(op["to"], np.float32)
            layer = a + (b - a) * ramp[..., None].astype(np.float32)
            layer[..., 3] *= op["amount"]
            img = Image.alpha_composite(img, Image.fromarray(np.clip(layer, 0, 255).astype(np.uint8), "RGBA"))
        elif kind == "filter":
            rgb, alpha = img.convert("RGB"), img.getchannel("A")
            done = Image.blend(rgb, _filtered(rgb, op["kind"]), op["amount"])
            if "box" in op:
                box = _pixel_box(img, place.box(op["box"], op["anchor"]))
                if box:
                    rgb.paste(done.crop(box), box[:2])
                done = rgb
            img = done.convert("RGBA")
            img.putalpha(alpha)
        elif kind == "copy":
            box = _pixel_box(img, place.box(op["box"], op["anchor"]))
            if box:
                part = img.crop(box)
                part = part.resize((max(1, round(part.width * op["scale"])), max(1, round(part.height * op["scale"]))), Image.LANCZOS)
                if op["flip"]:
                    part = ImageOps.mirror(part)
                tx, ty = place.point(*op["to"], op["anchor"])
                img.paste(part, (round(tx), round(ty)), part)  # the parts outside the picture are left off
        elif kind == "vignette":
            a = np.asarray(img, dtype=np.float32)
            a[..., :3] = effects._vignette(a[..., :3], op["amount"])
            img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
    out = Image.new("RGB", img.size, (255, 255, 255))
    out.paste(img, mask=img.getchannel("A"))
    return out


# Keeping


def _path(env_path: str) -> str:
    return os.path.join(os.path.dirname(env_path) or HERE, "tools.json")


def _slug(name: str) -> str:
    return store.slug(name, "arac")


def all_tools(env_path: str) -> list[dict[str, Any]]:
    """The saved tools, each checked again and with what it is (store.about: version, who made
    it, its code's source and licence, how far tested); a broken entry is skipped, never run."""
    out = []
    for t in store.load_quietly(_path(env_path)):
        try:
            out.append({"id": str(t["id"]), **checked(t), **store.about(t)})
        except (ValueError, KeyError, TypeError):
            continue
    return out


def find(env_path: str, name: str) -> dict[str, Any] | None:
    key = _slug(name)
    return next((t for t in all_tools(env_path) if t["id"] == key or t["name"].lower() == name.strip().lower()), None)


def save(env_path: str, tool: Any, mode: str | None = None) -> dict[str, Any]:
    """Checks and keeps `tool` (made on this computer, untested: store.about); returns it with
    its id. A tool of the same name is never replaced unasked: store.Exists, and the user
    chooses mode "update" (that one, its version one up) or "new" (the next free name,
    "Balon-2"). The other entries are kept as they are, broken ones too."""
    if mode not in (None, "new", "update"):
        raise ToolError("mode yalnızca new ya da update olabilir")
    good = checked(tool)

    def how(saved: list[Any]) -> tuple[list[Any], dict[str, Any]]:
        entries = [t for t in saved if isinstance(t, dict)]
        same = next((t for t in entries if str(t.get("name", "")).casefold() == good["name"].casefold()
                     or str(t.get("id")) == _slug(good["name"])), None)
        if same is not None and mode is None:
            raise store.Exists(str(same.get("id")), str(same.get("name") or good["name"]))
        if same is not None and mode == "update":
            try:
                version = store.about(same)["version"]
            except ValueError:
                version = 1
            kept = {"id": str(same.get("id")), **good, **store.about({"version": min(store.MAX_VERSION, version + 1)})}
            return [kept if t is same else t for t in saved], kept
        if len(saved) >= MAX_TOOLS:
            raise ToolError(f"en fazla {MAX_TOOLS} araç kaydedilebilir; önce birini sil")
        ids = {str(t.get("id")) for t in entries}
        names = {str(t.get("name", "")).casefold() for t in entries}
        name, n = good["name"], 1
        while _slug(name) in ids or name.casefold() in names:
            n += 1
            suffix = f"-{n}"
            name = good["name"][:40 - len(suffix)] + suffix
        kept = {"id": _slug(name), **good, "name": name, **store.about({})}
        return saved + [kept], kept

    return store.change(_path(env_path), how)


def delete(env_path: str, rid: str) -> bool:
    def how(saved: list[Any]) -> tuple[list[Any], bool]:
        left = [t for t in saved if not (isinstance(t, dict) and str(t.get("id")) == rid)]
        return (left, True) if len(left) != len(saved) else (saved, False)

    return store.change(_path(env_path), how)
