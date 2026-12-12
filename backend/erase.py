"""Erasing: a part of a picture taken away and the place filled as if it had never been there,
by LaMa (Suvorov et al., "Resolution-robust Large Mask Inpainting with Fourier Convolutions",
Samsung AI; Apache 2.0), in the ONNX export by Carve (Carve/LaMa-ONNX on Hugging Face,
lama_fp32.onnx, Apache 2.0, about 208 MB, fetched once into backend/models/). It runs on the
processor in a few seconds and keeps the graphics card free.

What is erased is the painted mask, or a meme's caption found here (find_text): white letters
with a dark outline (the classic look), at the top, the bottom or anywhere.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from typing import Any, Callable

from PIL import Image, ImageFilter

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL = ("lama_fp32.onnx", "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6", 208044816,
         "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/")
SIDE = 512  # the model's fixed size
MARGIN = 0.6  # the square drawn around what is erased: this much wider than it, for the model to see what is around
WHERE = ("top", "bottom", "all")
BAND = 0.4  # "top" and "bottom": this share of the picture's height
TEXT_DENSITY = 0.25  # a caption line: at least this share of its box is letter edges (photos: 0.12 at most, captions near 0.5)

_cache: dict[str, Any] = {}


class EraseError(RuntimeError):
    """An erase that cannot be done, in words for the user."""


def path() -> str:
    return os.path.join(DIR, MODEL[0])


def download(note: Callable[[str], None] | None = None) -> None:
    """Fetches the model when it is not here; kept only if its checksum is right."""
    if os.path.isfile(path()):
        return
    name, sha, size, where = MODEL
    if note:
        note(f"{name} ({size // 1_000_000} MB, bir kez indirilir)")
    os.makedirs(DIR, exist_ok=True)
    part = path() + ".part"
    digest = hashlib.sha256()
    try:
        req = urllib.request.Request(where + name, headers={"User-Agent": "meme-atolyesi"})
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as out:
            while chunk := r.read(1 << 20):
                digest.update(chunk)
                out.write(chunk)
    except OSError as e:
        _remove(part)
        raise EraseError(f"silme modeli indirilemedi; internet bağlantını kontrol et ({e})") from e
    if digest.hexdigest() != sha:
        _remove(part)
        raise EraseError("indirilen silme modeli bozuk çıktı; yeniden dene")
    os.replace(part, path())


def _remove(file: str) -> None:
    try:
        os.remove(file)
    except OSError:
        pass


def _session() -> Any:
    if "lama" not in _cache:
        import onnxruntime as ort

        download()
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, (os.cpu_count() or 2) - 1)  # one core left for the rest
        _cache["lama"] = ort.InferenceSession(path(), options, providers=["CPUExecutionProvider"])
    return _cache["lama"]


def unload() -> None:
    _cache.clear()


def find_text(image: Image.Image, where: str = "all") -> Image.Image | None:
    """A mask (L, 255 = erase) over the meme caption in image: bright letters with a dark
    outline (or dark letters with a bright one), in lines wider than they are tall, within
    the top or bottom BAND of the height (where "top"/"bottom"); None when none is found."""
    import cv2
    import numpy as np

    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    spread = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2)
    bright = ((grey > 200) & (spread < 40)).astype(np.uint8)
    dark = (grey < 60).astype(np.uint8)
    reach = max(2, round(min(w, h) / 200))
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    # A letter's stroke: bright beside dark, the edge every caption has.
    edge = bright & cv2.dilate(dark, ring) | dark & cv2.dilate(bright, ring)
    band = np.zeros_like(edge)
    if where == "top":
        band[: round(h * BAND)] = 1
    elif where == "bottom":
        band[h - round(h * BAND):] = 1
    else:
        band[:] = 1
    edge &= band
    # Letters next to each other make a line: joined sideways more than up and down.
    gap = max(3, round(w / 60))
    joined = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (gap * 2 + 1, max(3, gap // 2) * 2 + 1)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    mask = np.zeros((h, w), np.uint8)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        strokes = int(edge[y:y + bh, x:x + bw].sum())
        # A caption line: wide, not tiny, and dense with strokes (not a stray edge or a stripe).
        if bw < w * 0.08 or bh < h * 0.02 or bw < bh * 1.2 or strokes < bw * bh * TEXT_DENSITY:
            continue
        box = labels[y:y + bh, x:x + bw] == i
        # The letters: their edges, widened to the stroke (not every bright or dark thing in the line's box).
        letters = cv2.dilate(edge[y:y + bh, x:x + bw] * box, ring, iterations=2).astype(bool) & (bright[y:y + bh, x:x + bw] | dark[y:y + bh, x:x + bw]).astype(bool)
        mask[y:y + bh, x:x + bw] |= letters.astype(np.uint8)
    if not mask.any():
        return None
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * reach + 1, 4 * reach + 1)))
    return Image.fromarray(mask * 255, "L")


def _box(mask: Image.Image) -> tuple[int, int, int, int]:
    """The square around the mask, MARGIN wider, kept inside the picture where it fits."""
    left, top, right, bottom = mask.getbbox()
    w, h = mask.size
    side = round(max(right - left, bottom - top) * (1 + MARGIN)) + 16
    side = min(max(side, min(SIDE, w, h)), max(w, h))
    cx, cy = (left + right) / 2, (top + bottom) / 2
    x = int(min(max(cx - side / 2, 0), max(w - side, 0)))
    y = int(min(max(cy - side / 2, 0), max(h - side, 0)))
    return x, y, min(x + side, w), min(y + side, h)


def erase(image: Image.Image, mask: Image.Image) -> Image.Image:
    """image with the mask's white part (L, or the alpha of a painted RGBA mask: transparent =
    erase) filled by LaMa; the rest of the picture is untouched, pixel for pixel."""
    import numpy as np

    rgb = image.convert("RGB")
    if mask.mode == "RGBA":
        mask = mask.getchannel("A").point(lambda a: 255 if a < 128 else 0)
    mask = mask.convert("L").resize(rgb.size).point(lambda v: 255 if v >= 128 else 0)
    if not mask.getbbox():
        raise EraseError("silinecek bir yer yok: silmek istediğin yeri boya")
    box = _box(mask)
    crop, part = rgb.crop(box), mask.crop(box)
    size = crop.size
    x = np.asarray(crop.resize((SIDE, SIDE), Image.LANCZOS), np.float32).transpose(2, 0, 1)[None] / 255
    m = (np.asarray(part.resize((SIDE, SIDE), Image.NEAREST), np.float32) > 127).astype(np.float32)[None, None]
    out = _session().run(None, {"image": x, "mask": m})[0][0]
    filled = Image.fromarray(np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8)).resize(size, Image.LANCZOS)
    # Only the erased place changes; its edge blends over a few pixels.
    soft = part.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(1.5))
    result = rgb.copy()
    result.paste(Image.composite(filled, crop, soft), box[:2])
    return result


def erase_text(image: Image.Image, where: str = "all") -> Image.Image:
    """image with its caption (find_text) erased; EraseError when none is found."""
    mask = find_text(image, where)
    if mask is None:
        raise EraseError("fotoğrafta silinecek bir yazı bulamadım: yazının üstünü boyayıp 'sil' de")
    return erase(image, mask)
