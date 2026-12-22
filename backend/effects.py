"""Fixed picture tools that need no AI model, written here (not by the brain): looks for the
whole picture (VHS, glitch, old newspaper, ...) and building blocks for memes (two pictures
side by side or stacked, a border, an Instagram shape). Pure Pillow, NumPy and OpenCV on the
processor; they work with any provider, offline, in a second or two.

Every look takes a strength from 1 to 10 (5 when not said). The same picture and strength
always give the same result.
"""

from __future__ import annotations

import io
import os
import re
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

MAX_SIDE = 4096
HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.path.join(HERE, "..", "src", "meme-app", "fonts", "Anton-Regular.ttf")
RATIOS = {"1:1": (1, 1), "4:5": (4, 5), "9:16": (9, 16), "16:9": (16, 9)}
COLOURS = {"white": (255, 255, 255), "black": (0, 0, 0)}


def _np() -> Any:
    import numpy as np

    return np


def _rng(img: Image.Image) -> Any:
    return _np().random.default_rng(img.width * 7919 + img.height)


def _scale(img: Image.Image) -> float:
    """Sizes (lines, shifts, dots) follow the picture: 1 for a 600 px picture."""
    return max(img.size) / 600


def _grain(a: Any, amount: float, rng: Any) -> Any:
    np = _np()
    return a + rng.normal(0.0, amount, a.shape[:2]).astype(np.float32)[..., None]


def _out(a: Any) -> Image.Image:
    np = _np()
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def _vignette(a: Any, amount: float) -> Any:
    np = _np()
    h, w = a.shape[:2]
    y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
    return a * (1 - amount * np.clip(x * x + y * y - 0.3, 0, None))[..., None]


def deep_fried(img: Image.Image, s: int) -> Image.Image:
    """The "deep fried" meme: burnt colours, too much contrast and sharpness, JPEG crumbs."""
    img = ImageEnhance.Color(img).enhance(1 + 0.35 * s)
    img = ImageEnhance.Contrast(img).enhance(1 + 0.12 * s)
    img = ImageEnhance.Sharpness(img).enhance(1 + 0.6 * s)
    np = _np()
    a = np.asarray(img, dtype=np.float32)
    a[..., 0] *= 1 + 0.02 * s  # warmer: red up, blue down
    a[..., 2] *= 1 - 0.03 * s
    img = _out(_grain(a, 2.0 * s, _rng(img)))
    for _ in range(2):
        img = _jpeg(img, max(3, 32 - 3 * s))
    return img


def vhs(img: Image.Image, s: int) -> Image.Image:
    """An old video tape: colours slipping sideways, scan lines, a soft and noisy picture."""
    np = _np()
    k = _scale(img)
    w, h = img.size
    soft = img.resize((max(1, int(w / (1 + 0.08 * s))), h), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    a = np.asarray(ImageEnhance.Color(soft).enhance(1 - 0.04 * s), dtype=np.float32)
    shift = max(1, round(0.8 * s * k))
    a[..., 0] = np.roll(a[..., 0], -shift, axis=1)
    a[..., 2] = np.roll(a[..., 2], shift, axis=1)
    rng = _rng(img)
    for _ in range(s):  # bands of the tape that slipped
        top = int(rng.integers(0, h))
        band = slice(top, min(h, top + max(2, int(rng.integers(2, 12) * k))))
        a[band] = np.roll(a[band], int(rng.integers(-4, 5) * s * k / 2), axis=1)
    lines = max(2, round(3 * k))
    a[::lines] *= 1 - 0.04 * s
    return _out(_grain(a, 1.5 * s, rng))


def glitch(img: Image.Image, s: int) -> Image.Image:
    """A broken digital picture: slices torn sideways, colour channels apart."""
    np = _np()
    a = np.asarray(img, dtype=np.float32).copy()
    h, w = a.shape[:2]
    rng = _rng(img)
    for _ in range(2 * s):
        top = int(rng.integers(0, h))
        band = slice(top, min(h, top + int(rng.integers(max(2, h // 100), max(3, h // 15)))))
        a[band] = np.roll(a[band], int(rng.integers(-1, 2) * w * 0.012 * s * rng.random()), axis=1)
        if rng.random() < 0.3:
            a[band] = a[band][..., [1, 2, 0]]  # a slice in the wrong colours
    split = max(1, round(w * 0.002 * s))
    a[..., 0] = np.roll(a[..., 0], split, axis=1)
    a[..., 2] = np.roll(a[..., 2], -split, axis=0)
    return _out(a)


def newspaper(img: Image.Image, s: int) -> Image.Image:
    """An old newspaper print: grey dots of ink (halftone) on yellowed paper.

    The dots follow the short side (about 100 across at strength 6, fewer when stronger), so
    a small or tall photo keeps its face; a little of the photo's own detail is printed
    under the dots, as a real print's fine lines would be."""
    np = _np()
    gray = np.asarray(ImageEnhance.Contrast(img.convert("L")).enhance(1 + 0.06 * s), dtype=np.float32) / 255
    h, w = gray.shape
    cell = max(3, round(min(w, h) / (150 - 8 * s)))
    small = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).resize((max(1, w // cell), max(1, h // cell)), Image.BOX),
                       dtype=np.float32) / 255
    ink = 1 - small.repeat(cell, 0).repeat(cell, 1)
    ink = np.pad(ink, ((0, max(0, h - ink.shape[0])), (0, max(0, w - ink.shape[1]))), mode="edge")[:h, :w]
    y, x = np.mgrid[0:h, 0:w]
    centre = ((y % cell - cell / 2 + 0.5) ** 2 + (x % cell - cell / 2 + 0.5) ** 2) ** 0.5 / (cell / 2)
    dots = np.clip((np.sqrt(ink) * 1.15 - centre) * cell / 2 + 0.5, 0, 1)  # a dot as big as the darkness there, soft-edged
    detail = 0.35 - 0.02 * s
    paper = np.array([238, 228, 200], dtype=np.float32)
    a = paper * (1 - ((1 - detail) * dots + detail * (1 - gray))[..., None] * 0.85)
    return _out(_grain(a, 4.0, _rng(img)))


def old_photo(img: Image.Image, s: int) -> Image.Image:
    """A faded old photograph: sepia, washed-out blacks, dark corners, grain."""
    np = _np()
    a = np.asarray(img.filter(ImageFilter.GaussianBlur(0.3 * s * _scale(img) / 3)), dtype=np.float32)
    sepia = a @ np.array([[0.393, 0.349, 0.272], [0.769, 0.686, 0.534], [0.189, 0.168, 0.131]], dtype=np.float32)
    t = min(1.0, 0.25 + 0.075 * s)
    a = a * (1 - t) + sepia * t
    a = 20 * s / 10 + a * (1 - 0.025 * s)  # the blacks faded
    a = _vignette(a, 0.06 * s)
    return _out(_grain(a, 1.2 * s, _rng(img)))


def pixel_art(img: Image.Image, s: int) -> Image.Image:
    """Big pixels and few colours, like an old video game."""
    w, h = img.size
    across = max(16, round(160 - 13 * s))  # pixels across the short side
    block = max(2, round(min(w, h) / across))
    small = img.resize((max(1, w // block), max(1, h // block)), Image.BOX)
    small = small.quantize(colors=max(8, 40 - 3 * s), method=Image.Quantize.MEDIANCUT).convert("RGB")
    return small.resize((small.width * block, small.height * block), Image.NEAREST).resize((w, h), Image.NEAREST)


def noir(img: Image.Image, s: int) -> Image.Image:
    """Dramatic black and white: deep blacks, bright whites, dark corners."""
    np = _np()
    g = np.asarray(img.convert("L"), dtype=np.float32) / 255
    curve = 1 / (1 + np.exp(-(g - 0.5) * (4 + 0.8 * s)))  # an S curve: more contrast
    lo, hi = 1 / (1 + np.exp((4 + 0.8 * s) / 2)), 1 / (1 + np.exp(-(4 + 0.8 * s) / 2))
    a = ((curve - lo) / (hi - lo) * 255)[..., None].repeat(3, 2)
    return _out(_grain(_vignette(a, 0.05 * s), 0.8 * s, _rng(img)))


def comic(img: Image.Image, s: int) -> Image.Image:
    """A comic book drawing: flat colours and black outlines.

    The colours are flattened in brightness only (Lab L in a few steps, the hue smoothed but
    kept), so skin stays skin-coloured instead of turning grey or green as it would with each
    of red, green and blue cut into steps."""
    import cv2

    np = _np()
    a = np.asarray(img)
    smooth = a
    for _ in range(1 + s // 4):
        smooth = cv2.bilateralFilter(smooth, 9, 60, 60)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB).astype(np.float32)
    levels = max(4, 10 - s // 2)
    step = 256 / levels
    lab[..., 0] = np.clip((np.floor(lab[..., 0] / step) + 0.6) * step, 0, 255)
    sigma = 1 + 0.3 * s * _scale(img)
    lab[..., 1:] = cv2.GaussianBlur(lab[..., 1:], (0, 0), sigma)
    lab[..., 1:] = 128 + (lab[..., 1:] - 128) * (1.25 + 0.04 * s)  # comic colours are bolder
    flat = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    gray = cv2.medianBlur(cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY), 7)
    block = max(3, round(11 * _scale(img))) | 1
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, 4 + (10 - s) // 2)
    # Lone specks (grain, JPEG blocks) are not outlines: only lines a few pixels long stay.
    count, parts, stats, _ = cv2.connectedComponentsWithStats(255 - edges, connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < max(6, round(14 * _scale(img) ** 2))
    small[0] = False
    edges[small[parts]] = 255
    return Image.fromarray(np.where(edges[..., None] > 0, flat, 0).astype(np.uint8))


def mirror(img: Image.Image, s: int) -> Image.Image:
    """The picture flipped left to right."""
    return ImageOps.mirror(img)


LOOKS: dict[str, Callable[[Image.Image, int], Image.Image]] = {
    "deep_fried": deep_fried, "vhs": vhs, "glitch": glitch, "newspaper": newspaper, "old_photo": old_photo,
    "pixel_art": pixel_art, "noir": noir, "comic": comic, "mirror": mirror,
}


def look(img: Image.Image, name: str, strength: int = 5) -> Image.Image:
    """`img` with the look `name` (LOOKS) at strength 1-10. Raises KeyError for an unknown look."""
    return _fit(LOOKS[name](img.convert("RGB"), max(1, min(10, int(strength)))))


def _fit(img: Image.Image) -> Image.Image:
    if max(img.size) > MAX_SIDE:
        img = img.copy()
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


# English words that are no Turkish words (the same list as router.js ENGLISH).
ENGLISH = set(("the you your youre you're when me my mine is are was were and this that these what why how who it its it's "
               "i i'm im to of be been not with just fine like can can't do does did don't doesn't so get got have has had all but for "
               "at we they he she him her if or one love life when's will would should could nobody everyone something nothing really "
               "meanwhile literally bro guys gonna wanna yes yeah okay ok monday friday weekend work school me: him: her: expectation reality "
               "before after then now always never every day night time people friend friends mom dad").split())


def tr_upper(text: str) -> str:
    """Capitals by Turkish rules (i -> İ, ı -> I; str.upper turns i into I), unless the text
    is plainly English (no Turkish letters, mostly English words), as router.js capitals."""
    words = re.findall(r"[^\W\d_']+(?:'[^\W\d_]+)?:?", text.lower())
    if words and not re.search("[çğıöşüÇĞİÖŞÜ]", text):
        share = sum(w in ENGLISH for w in words) / len(words)
        if share >= (0.34 if len(words) <= 3 else 0.25):
            return text.upper()
    return text.replace("i", "İ").upper()


def _font(size: int) -> Any:
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default(size)


def _label(img: Image.Image, text: str) -> Image.Image:
    """`text` in capitals at the top of `img`, white with a black outline, as big as fits."""
    text = tr_upper(text.strip())
    if not text:
        return img
    img = img.copy()
    draw = ImageDraw.Draw(img)
    size = max(10, min(img.width // 6, img.height // 7))
    while size > 10:
        font = _font(size)
        box = draw.textbbox((0, 0), text, font=font, stroke_width=max(1, size // 12))
        if box[2] - box[0] <= img.width * 0.92:
            break
        size = int(size * 0.9)
    font = _font(size)
    stroke = max(1, size // 12)
    box = draw.textbbox((0, 0), text, font=font, stroke_width=stroke)
    x = (img.width - (box[2] - box[0])) // 2 - box[0]
    draw.text((x, max(2, img.height // 40) - box[1]), text, font=font, fill=(255, 255, 255), stroke_width=stroke, stroke_fill=(0, 0, 0))
    return img


def combine(first: Image.Image, second: Image.Image, stacked: bool = False, labels: list[str] | None = None) -> Image.Image:
    """Two pictures side by side (the same height) or one above the other (the same width),
    with a thin white gap; labels (one for each, may be empty) written at their tops."""
    first, second = first.convert("RGB"), second.convert("RGB")
    if stacked:
        width = min(first.width, second.width, MAX_SIDE)
        first, second = (im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS) for im in (first, second))
    else:
        height = min(first.height, second.height, MAX_SIDE)
        first, second = (im.resize((max(1, round(im.width * height / im.height)), height), Image.LANCZOS) for im in (first, second))
    labels = (labels or []) + ["", ""]
    first, second = _label(first, labels[0]), _label(second, labels[1])
    gap = max(2, round(max(first.size) * 0.012))
    if stacked:
        out = Image.new("RGB", (first.width, first.height + gap + second.height), (255, 255, 255))
        out.paste(first, (0, 0))
        out.paste(second, (0, first.height + gap))
    else:
        out = Image.new("RGB", (first.width + gap + second.width, first.height), (255, 255, 255))
        out.paste(first, (0, 0))
        out.paste(second, (first.width + gap, 0))
    return _fit(out)


def border(img: Image.Image, size: int = 5, colour: str = "white") -> Image.Image:
    """`img` in a frame `size` (1-10) wide: 1 is thin, 10 about a tenth of its short side."""
    px = max(1, round(min(img.size) * 0.01 * max(1, min(10, int(size)))))
    return _fit(ImageOps.expand(img.convert("RGB"), border=px, fill=COLOURS.get(colour, COLOURS["white"])))


def reshape(img: Image.Image, ratio: str) -> Image.Image:
    """`img` in the shape `ratio` (RATIOS, width:height) for Instagram, nothing cut off: it
    sits whole in the middle, the space round it filled with a blurred, bigger copy of itself."""
    img = img.convert("RGB")
    rw, rh = RATIOS[ratio]
    w, h = img.size
    if w * rh >= h * rw:  # wider than the shape: room above and below
        W, H = w, round(w * rh / rw)
    else:
        W, H = round(h * rw / rh), h
    cover = max(W / w, H / h)
    back = img.resize((max(1, round(w * cover)), max(1, round(h * cover))), Image.LANCZOS)
    left, top = (back.width - W) // 2, (back.height - H) // 2
    back = back.crop((left, top, left + W, top + H)).filter(ImageFilter.GaussianBlur(max(W, H) / 40))
    back = ImageEnhance.Brightness(back).enhance(0.8)
    back.paste(img, ((W - w) // 2, (H - h) // 2))
    return _fit(back)
