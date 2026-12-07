"""Finds faces and people in a picture, so a change can keep the face and touch only the person.

- Faces: YuNet (backend/models/face_detection_yunet_2023mar.onnx, about 230 KB, MIT licence;
  see face_detection_yunet.LICENSE).
- People: PP-HumanSeg (backend/models/human_segmentation_pphumanseg_2023mar.onnx, about 6 MB,
  Apache 2.0, PaddlePaddle Authors; see human_segmentation_pphumanseg.LICENSE), which marks
  the pixels that belong to a person, so "Kaslı yap" leaves the room and the things in it alone.

Both come from the OpenCV model zoo and run through OpenCV on the processor in a fraction of
a second; nothing is downloaded. Without OpenCV `available()` is False and the app says so.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any

from PIL import Image

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL = os.path.join(MODELS, "face_detection_yunet_2023mar.onnx")
PERSON_MODEL = os.path.join(MODELS, "human_segmentation_pphumanseg_2023mar.onnx")
PERSON_SIDE = 192  # the size PP-HumanSeg works at
# Faces are looked for in a copy at most this wide/high: faster, and YuNet is made for it.
SEARCH_SIDE = 1024


def available() -> bool:
    return importlib.util.find_spec("cv2") is not None and os.path.isfile(MODEL) and os.path.isfile(PERSON_MODEL)


def find(img: Image.Image, min_score: float = 0.7) -> list[dict[str, Any]]:
    """Faces as boxes in the picture's own pixels, the biggest first, each with five points
    (kps: eyes, nose tip, mouth corners)."""
    import cv2
    import numpy as np

    scale = min(1.0, SEARCH_SIDE / max(img.size))
    small = img.convert("RGB")
    if scale < 1:
        small = small.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)
    bgr = np.ascontiguousarray(np.array(small)[:, :, ::-1])
    detector = cv2.FaceDetectorYN.create(MODEL, "", (bgr.shape[1], bgr.shape[0]), min_score)
    _, found = detector.detect(bgr)
    faces = []
    for row in [] if found is None else found:
        x, y, w, h = (float(v) / scale for v in row[:4])
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(float(img.width), x + w), min(float(img.height), y + h)
        if x1 > x0 and y1 > y0:
            # Five points: the eyes, the nose tip, the mouth's corners (the picture's left one first).
            face = {"x": round(x0), "y": round(y0), "w": round(x1 - x0), "h": round(y1 - y0), "score": round(float(row[-1]), 3)}
            if len(row) >= 15:
                face["kps"] = [[round(float(row[4 + 2 * i]) / scale, 1), round(float(row[5 + 2 * i]) / scale, 1)] for i in range(5)]
            faces.append(face)
    faces.sort(key=lambda f: f["w"] * f["h"], reverse=True)
    return faces


def person_mask(img: Image.Image, grow: int = 0) -> Image.Image:
    """White where a person is, black elsewhere, at the picture's size; widened by `grow`
    pixels (room for bigger arms and shoulders)."""
    import cv2
    import numpy as np

    rgb = np.asarray(img.convert("RGB").resize((PERSON_SIDE, PERSON_SIDE), Image.BILINEAR), dtype=np.float32)
    net = cv2.dnn.readNet(PERSON_MODEL)
    net.setInput(cv2.dnn.blobFromImage((rgb / 255.0 - 0.5) / 0.5))
    scores = net.forward()[0]  # (background, person) x 192 x 192
    small = ((scores[1] > scores[0]).astype(np.uint8)) * 255
    # Grown at a working size of at most 512 px: fast, and smooth enough for a mask.
    scale = min(1.0, 512 / max(img.size))
    work = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    mask = cv2.resize(small, work, interpolation=cv2.INTER_LINEAR)
    r = max(0, round(grow * scale))
    if r:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return Image.fromarray(mask).resize(img.size, Image.BILINEAR).point(lambda v: 255 if v >= 128 else 0)


MUSCLE_DEPTH = 2.5  # face heights below the chin that "Kaslı yap" reaches: shoulders, upper arms, chest


def muscle_mask(img: Image.Image, grow: int, keep: int, face: dict[str, Any] | None = None) -> Image.Image:
    """Where "Kaslı yap" may draw: the bare skin of the person (arms, neck), widened by `grow`
    pixels into the room only, and a band along the person's outline (so shoulders and arms can
    get wider). The clothes, `keep` pixels in from the outline, are left out, so a t-shirt keeps
    its print and nothing (tattoos, other clothes) is invented on it. With `face`, only down to
    MUSCLE_DEPTH face heights below it: in a whole-body photo the hands, legs and feet stay as
    they are (no new shoes, no other pose)."""
    import cv2
    import numpy as np

    scale = min(1.0, 512 / max(img.size))
    work = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    person = np.asarray(person_mask(img).resize(work, Image.NEAREST))
    ycrcb = cv2.cvtColor(np.asarray(img.convert("RGB").resize(work, Image.BILINEAR)), cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycrcb, (40, 135, 77), (255, 180, 135))  # a common skin-colour range
    skin = cv2.morphologyEx(skin & person, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    def disc(r: int) -> Any:
        r = max(1, round(r * scale))
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

    band = cv2.dilate(person, disc(grow)) & ~cv2.erode(person, disc(keep))
    # Bare skin grows outwards (into the room), never over the clothes: a hand held in front
    # of a t-shirt must not take its print with it.
    area = band | skin | (cv2.dilate(skin, disc(grow)) & ~person)
    rows = np.flatnonzero(person.any(axis=1))
    if len(rows):  # bigger arms grow sideways and up, never onto what is below the person
        area[rows[-1] + 1:] = 0
    if face is not None:
        area[max(0, round((face["y"] + face["h"] * (1 + MUSCLE_DEPTH)) * scale)):] = 0
    return Image.fromarray(area).resize(img.size, Image.BILINEAR).point(lambda v: 255 if v >= 128 else 0)


def arms_covered(img: Image.Image, face: dict[str, Any]) -> bool:
    """Whether the person's arms are in sleeves (a jacket, a long-sleeved top): little bare
    skin beside the torso, from the chin down to MUSCLE_DEPTH face heights. Then "Kaslı yap"
    asks for muscles under the sleeves, not bare arms."""
    import cv2
    import numpy as np

    scale = min(1.0, 512 / max(img.size))
    work = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    person = np.asarray(person_mask(img).resize(work, Image.NEAREST)) > 0
    ycrcb = cv2.cvtColor(np.asarray(img.convert("RGB").resize(work, Image.BILINEAR)), cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycrcb, (40, 135, 77), (255, 180, 135)) > 0
    arms = person.copy()
    top = round((face["y"] + face["h"]) * scale)
    bottom = round((face["y"] + face["h"] * (1 + MUSCLE_DEPTH)) * scale)
    middle = face["x"] + face["w"] / 2
    arms[:top] = False
    arms[bottom:] = False
    arms[:, max(0, round((middle - face["w"] * 1.35) * scale)):max(0, round((middle + face["w"] * 1.35) * scale))] = False
    return bool(arms.sum() > 50 and (skin & arms).sum() < 0.15 * arms.sum())


def chest_mask(img: Image.Image, face: dict[str, Any]) -> Image.Image:
    """Where the chest pass of "Kaslı yap" may draw: the person's clothes from the chin down
    to about the belly (2.6 face heights below it), and sideways only the middle of the torso
    (1.35 face widths each side of the face's middle): the shoulders and arms are the first
    pass's, and a phone or hand at the side stays as it is. Bare skin (a hand held in front,
    the neck) is left out. The print on the shirt is inside: it is put back from the photo
    after (local_ai.printed)."""
    import cv2
    import numpy as np

    scale = min(1.0, 512 / max(img.size))
    work = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    person = np.asarray(person_mask(img).resize(work, Image.NEAREST))
    ycrcb = cv2.cvtColor(np.asarray(img.convert("RGB").resize(work, Image.BILINEAR)), cv2.COLOR_RGB2YCrCb)
    skin = cv2.inRange(ycrcb, (40, 135, 77), (255, 180, 135))
    skin = cv2.dilate(skin & person, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    area = person & ~skin
    middle = face["x"] + face["w"] / 2
    left = max(0, round((middle - face["w"] * 1.35) * scale))
    right = max(0, round((middle + face["w"] * 1.35) * scale))
    top = max(0, round((face["y"] + face["h"]) * scale))
    bottom = max(0, round((face["y"] + face["h"] * 3.6) * scale))
    area[:top] = 0
    area[bottom:] = 0
    area[:, :left] = 0
    area[:, right:] = 0
    return Image.fromarray(area).resize(img.size, Image.BILINEAR).point(lambda v: 255 if v >= 128 else 0)
