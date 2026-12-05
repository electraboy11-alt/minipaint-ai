"""Finds faces in a picture, so a character change can keep them as they are.

Uses YuNet (backend/models/face_detection_yunet_2023mar.onnx, about 230 KB, MIT licence,
from the OpenCV model zoo; see face_detection_yunet.LICENSE) through OpenCV. It runs on the
processor in a fraction of a second and needs no download. Without OpenCV `available()` is
False and the app says so.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any

from PIL import Image

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "face_detection_yunet_2023mar.onnx")
# Faces are looked for in a copy at most this wide/high: faster, and YuNet is made for it.
SEARCH_SIDE = 1024


def available() -> bool:
    return importlib.util.find_spec("cv2") is not None and os.path.isfile(MODEL)


def find(img: Image.Image, min_score: float = 0.7) -> list[dict[str, Any]]:
    """Faces as boxes in the picture's own pixels, the biggest first."""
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
            faces.append({"x": round(x0), "y": round(y0), "w": round(x1 - x0), "h": round(y1 - y0), "score": round(float(row[-1]), 3)})
    faces.sort(key=lambda f: f["w"] * f["h"], reverse=True)
    return faces
