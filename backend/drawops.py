"""Tools the brain makes for itself: a name, a few parameters and a list of drawing steps
("ops") from a fixed set, kept in backend/tools.json and run on the photo by name.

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

Colours: white black red green blue yellow orange pink purple grey brown transparent, or
"#rgb", "#rrggbb", "#rrggbbaa" (the last two digits: how opaque).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

import effects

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
KINDS = {"shape", "line", "text", "adjust", "blur", "tint", "effect", "flip", "rotate", "crop", "pad", "noise", "vignette"}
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
    if kind in ("shape", "line", "text", "blur"):
        out["anchor"] = anchor
    if kind == "shape":
        shape = op.get("kind")
        if shape in ("ellipse", "rect", "round_rect"):
            out["box"] = _box(op.get("box"), where)
        elif shape in ("polygon", "triangle"):
            out["points"] = _points(op.get("points"), where, 3)
            shape = "polygon"
        else:
            raise ToolError(f"{where}: kind must be ellipse, rect, round_rect or polygon")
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
    ops_in = tool.get("ops")
    if not isinstance(ops_in, list) or not 1 <= len(ops_in) <= MAX_OPS:
        raise ToolError(f"ops must be a list of 1 to {MAX_OPS} steps")
    names = {p["name"] for p in params}
    ops = [_op(op, n, names) for n, op in enumerate(ops_in, 1)]
    return {"name": name, "description": " ".join(str(tool.get("description", "")).split())[:300], "params": params, "ops": ops}


def uses_face(tool: dict[str, Any]) -> bool:
    return any(op.get("anchor") == "face" for op in tool["ops"])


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
    y = y0 + (h - size * 1.15 * len(lines)) / 2
    for ln in lines:
        lw = draw.textlength(ln, font=font)
        x = x0 if op["align"] == "left" else x1 - lw if op["align"] == "right" else x0 + (w - lw) / 2
        draw.text((x, y), ln, font=font, fill=tuple(op["colour"]), stroke_width=stroke, stroke_fill=tuple(op["outline"]))
        y += size * 1.15
    return Image.alpha_composite(img, layer)


def _shape(img: Image.Image, op: dict[str, Any], place: _Place) -> Image.Image:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    width = max(0, round(place.size(op.get("width", 0), op["anchor"])))
    fill = tuple(op["fill"]) if op.get("fill") else None
    outline = tuple(op["outline"]) if op.get("outline") else None
    if op["op"] == "line":
        pts = [place.point(x, y, op["anchor"]) for x, y in op["points"]]
        draw.line(pts, fill=tuple(op["colour"]), width=max(1, width), joint="curve")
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


def run(image: Image.Image, tool: dict[str, Any], args: dict[str, Any] | None = None,
        face: dict[str, Any] | None = None) -> Image.Image:
    """`tool` (checked again here) run on `image`; `args` fill its params (their defaults
    otherwise); `face` ({x, y, w, h} in pixels) for the ops anchored to a face."""
    import numpy as np

    tool = checked(tool)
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
    folded = name.lower().translate(str.maketrans("çğıöşüâî", "cgiosuai"))
    return re.sub(r"[^a-z0-9]+", "-", folded).strip("-")[:40] or "arac"


def all_tools(env_path: str) -> list[dict[str, Any]]:
    try:
        with open(_path(env_path), encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return []
    out = []
    for t in saved if isinstance(saved, list) else []:
        try:
            out.append({"id": str(t["id"]), **checked(t)})
        except (ToolError, KeyError, TypeError):
            continue  # a broken entry is skipped, never run
    return out


def find(env_path: str, name: str) -> dict[str, Any] | None:
    key = _slug(name)
    return next((t for t in all_tools(env_path) if t["id"] == key or t["name"].lower() == name.strip().lower()), None)


def save(env_path: str, tool: Any) -> dict[str, Any]:
    """Checks and keeps `tool` (replacing one of the same name); returns it with its id."""
    good = checked(tool)
    rid = _slug(good["name"])
    kept = [t for t in all_tools(env_path) if t["id"] != rid]
    if len(kept) >= MAX_TOOLS:
        raise ToolError(f"en fazla {MAX_TOOLS} araç kaydedilebilir; önce birini sil")
    kept.append({"id": rid, **good})
    with open(_path(env_path), "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=1)
    return {"id": rid, **good}


def delete(env_path: str, rid: str) -> bool:
    kept = all_tools(env_path)
    left = [t for t in kept if t["id"] != rid]
    if len(left) == len(kept):
        return False
    with open(_path(env_path), "w", encoding="utf-8") as f:
        json.dump(left, f, ensure_ascii=False, indent=1)
    return True
