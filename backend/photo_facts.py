"""What a photo is like, read on this computer, so the brain can plan for it without seeing it.

The brain (brain.py, Gemini) is sent text only, never a photo. These are a few measurements
made here with what the app already has (the YuNet face finder of faces.py and plain
arithmetic: no model is loaded, nothing is downloaded, a fraction of a second on the
processor): the picture's size and light, whether it was saved as a low quality JPEG, and for
each face where it is (counted from the left, as "soldaki", "ortadaki", "sağdaki" are), how big,
how far turned and how sharp. describe() puts them in a few Turkish words for the brain.
"""

from __future__ import annotations

from typing import Any

from PIL import Image

MAX_FACES = 10  # the places the app can name (faceswap.PLACES): more are only counted
SMALL = 0.12  # a face shorter than this share of the picture's height is small (hard to change well)
BIG = 0.35  # and taller than this, big (a close-up)
DARK = 70  # mean lightness (0-255) of a face, or a picture, too dark to show its features
BRIGHT = 200  # and of one washed out
FRONT = 0.15  # a face turned less than this (eye distances, faceswap.turn) looks at the camera


def read(img: Image.Image) -> dict[str, Any]:
    """The photo's measurements: {"width", "height", "light", "jpeg", "faces": [{"place",
    "size", "turn", "detail", "light"}], "more_faces"}. light: mean lightness 0-255; jpeg: how
    much a JPEG's blocks show (about 1 for none, local_ai.JPEG_SEEN and up: low quality);
    size: the face's height as a share of the picture's; turn: eye distances, negative to the
    picture's left; detail: faceswap.face_detail (about 3 clean, 1.5 very blurry)."""
    import numpy as np

    import faces
    import faceswap
    import local_ai

    rgb = img.convert("RGB")
    a = np.asarray(rgb)
    grey = np.asarray(rgb.convert("L"), dtype=np.float32)
    found = [f for f in faces.find(rgb) if f.get("kps") is not None]
    shown = sorted(found[:MAX_FACES], key=lambda f: f["x"] + f["w"] / 2)  # counted from the left
    out: list[dict[str, Any]] = []
    for n, f in enumerate(shown):
        x0, y0 = max(0, f["x"]), max(0, f["y"])
        box = grey[y0:y0 + f["h"], x0:x0 + f["w"]]
        out.append({
            "place": place(n, len(shown)),
            "size": round(f["h"] / rgb.height, 2),
            "turn": round(float(faceswap.turn(f["kps"])), 2),
            "detail": round(faceswap.face_detail(a, f["kps"]), 2),
            "light": round(float(box.mean())) if box.size else None,
        })
    return {
        "width": rgb.width, "height": rgb.height, "light": round(float(grey.mean())),
        "jpeg": round(local_ai.blockiness(rgb, np.ones(grey.shape, dtype=bool)), 2),
        "faces": out, "more_faces": max(0, len(found) - len(shown)),
    }


def place(n: int, count: int) -> str:
    """The n-th face from the left (0 first) by the words the user says: "left", "middle",
    "right" for two or three faces, its number from the left for more ("" for one face)."""
    if count == 1:
        return ""
    if count == 2:
        return ("left", "right")[n]
    if count == 3:
        return ("left", "middle", "right")[n]
    return str(n + 1)


PLACE_WORDS = {"left": "soldaki", "middle": "ortadaki", "right": "sağdaki"}


def describe(facts: dict[str, Any], what: str = "Düzenlenen fotoğraf") -> str:
    """facts (read) in a few Turkish words for the brain: "Düzenlenen fotoğraf (yerel ölçüm):
    1200x800, düşük kaliteli JPEG; 2 yüz: soldaki büyük, önden, net; sağdaki küçük, yana
    dönük, bulanık." Values that are not numbers are left out (they come from the page)."""
    import faceswap
    import local_ai

    def number(v: Any) -> float | None:
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    said = []
    w, h = number(facts.get("width")), number(facts.get("height"))
    if w and h:
        said.append(f"{int(w)}x{int(h)}")
    light = number(facts.get("light"))
    if light is not None and light < DARK:
        said.append("karanlık")
    elif light is not None and light > BRIGHT:
        said.append("çok aydınlık")
    jpeg = number(facts.get("jpeg"))
    if jpeg is not None and jpeg >= local_ai.JPEG_SEEN:
        said.append("düşük kaliteli JPEG (bloklu)")
    head = f"{what} (yerel ölçüm): " + (", ".join(said) or "ölçülemedi")
    found = [f for f in facts.get("faces") or [] if isinstance(f, dict)][:MAX_FACES]
    more = number(facts.get("more_faces")) or 0
    if not found:
        return head + "; yüz bulunamadı."
    parts = []
    for n, f in enumerate(found):
        words = []
        where = str(f.get("place") or "")
        name = PLACE_WORDS.get(where) or (f"soldan {where}." if where.isdigit() else "")
        size, turn, detail, face_light = (number(f.get(k)) for k in ("size", "turn", "detail", "light"))
        if size is not None:
            words.append("küçük" if size < SMALL else "büyük (yakın çekim)" if size > BIG else "orta boy")
        if turn is not None:
            words.append("önden" if abs(turn) < FRONT else "yana dönük" if abs(turn) < faceswap.PROFILE else "neredeyse profilden")
        if detail is not None:
            words.append("bulanık" if detail < faceswap.LOW_DETAIL else "net")
        if face_light is not None and face_light < DARK:
            words.append("karanlık")
        parts.append(" ".join(filter(None, [name, ", ".join(words)])) or f"{n + 1}. yüz")
    count = len(found) + int(more)
    return head + f"; {count} yüz: " + "; ".join(parts) + (f"; ve {int(more)} yüz daha" if more else "") + "."
