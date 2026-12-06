"""Puts the face of the person in one photo on the person in another (face swap).

Models, downloaded the first time (about 450 MB, into backend/models/, checked by SHA-256),
from FaceFusion's model assets (github.com/facefusion/facefusion-assets):
- inswapper_128_fp16.onnx: draws a face, 128x128, with the identity it is given, in the pose,
  light and expression of the face it replaces. By InsightFace (Jia Guo, Jiankang Deng et al.).
- arcface_w600k_r50.onnx: reads a face's identity (512 numbers). InsightFace's ArcFace.
InsightFace releases these models for non-commercial use only: fine for personal memes, not
for an app that is sold. Both run with onnxruntime on the processor (a 128 px face is fast).

The faces are found and their five points (eyes, nose, mouth corners) given by faces.find; each
face is turned upright and scaled to the size the models were trained on, by those points.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import urllib.request
from typing import Any, Callable

from PIL import Image

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/"
MODELS = {
    "swapper": ("inswapper_128_fp16.onnx", "c4eccca86ad177586c85c28bf1a64a9d9ed237e283a15818d831f7facfd3f420", 277680829),
    "identity": ("arcface_w600k_r50.onnx", "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1", 174388474),
}
# Where ArcFace expects the five points in its 112x112 face (InsightFace's template).
TEMPLATE = ((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041))
SIZE = 128  # the swapper's face

_cache: dict[str, Any] = {}


class SwapError(RuntimeError):
    """A face swap that cannot be done, in words for the user."""


def available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("onnxruntime", "onnx", "cv2"))


def path(kind: str) -> str:
    return os.path.join(DIR, MODELS[kind][0])


def missing() -> list[str]:
    return [k for k in MODELS if not os.path.isfile(path(k))]


def download(note: Callable[[str], None] | None = None) -> None:
    """Fetches the models that are not here yet; a file is kept only if its checksum is right."""
    for kind in missing():
        name, sha, size = MODELS[kind]
        if note:
            note(f"{name} ({size // 1_000_000} MB, bir kez indirilir)")
        part = path(kind) + ".part"
        digest = hashlib.sha256()
        try:
            req = urllib.request.Request(ASSETS + name, headers={"User-Agent": "meme-atolyesi"})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as out:
                while chunk := r.read(1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
        except OSError as e:
            _remove(part)
            raise SwapError(f"yüz değiştirme modeli indirilemedi; internet bağlantını kontrol et ({e})") from e
        if digest.hexdigest() != sha:
            _remove(part)
            raise SwapError("indirilen yüz değiştirme modeli bozuk çıktı; yeniden dene")
        os.replace(part, path(kind))


def _remove(file: str) -> None:
    try:
        os.remove(file)
    except OSError:
        pass


def _models() -> tuple[Any, Any, Any]:
    """The two sessions and the swapper's identity matrix (the last weight in its file, which
    turns an ArcFace identity into the one the swapper reads)."""
    if "swapper" not in _cache:
        import onnx
        import onnxruntime as ort
        from onnx import numpy_helper

        options = ort.SessionOptions()
        options.log_severity_level = 3
        cpu = ["CPUExecutionProvider"]
        _cache["swapper"] = ort.InferenceSession(path("swapper"), options, providers=cpu)
        _cache["identity"] = ort.InferenceSession(path("identity"), options, providers=cpu)
        _cache["emap"] = numpy_helper.to_array(onnx.load(path("swapper")).graph.initializer[-1]).astype("float32")
    return _cache["swapper"], _cache["identity"], _cache["emap"]


def unload() -> None:
    _cache.clear()


def _matrix(kps: Any, size: int) -> Any:
    """The affine transform from the photo to the upright face of `size` pixels."""
    import cv2
    import numpy as np

    if kps is None:
        raise SwapError("yüzün duruşu okunamadı; yüzün daha net göründüğü bir fotoğraf dene")
    dst = np.array(TEMPLATE, dtype=np.float32)
    if size % 112 == 0:
        dst = dst * (size / 112)
    else:  # 128: InsightFace's template for it is the 112 one moved 8 px right
        dst = (dst + np.array([8.0, 0.0], dtype=np.float32)) * (size / 128)
    m, _ = cv2.estimateAffinePartial2D(np.array(kps, dtype=np.float32), dst, method=cv2.LMEDS)
    if m is None:
        raise SwapError("yüzün duruşu okunamadı; yüzün daha net göründüğü bir fotoğraf dene")
    return m


def identity(rgb: Any, kps: Any) -> Any:
    """The face's identity, as the swapper reads it (unit length)."""
    import cv2
    import numpy as np

    _, reader, emap = _models()
    face = cv2.warpAffine(rgb, _matrix(kps, 112), (112, 112), borderValue=0.0)
    blob = ((face.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    emb = reader.run(None, {reader.get_inputs()[0].name: blob})[0][0]
    latent = (emb / np.linalg.norm(emb)) @ emap
    return (latent / np.linalg.norm(latent)).astype(np.float32)[None]


def _draw(rgb: Any, kps: Any, latent: Any) -> tuple[Any, Any]:
    """The new face, 128x128 RGB, and the transform it was drawn in."""
    import cv2
    import numpy as np

    swapper, _, _ = _models()
    m = _matrix(kps, SIZE)
    face = cv2.warpAffine(rgb, m, (SIZE, SIZE), borderValue=0.0)
    blob = (face.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    out = swapper.run(None, {"target": blob, "source": latent})[0][0]
    return (np.clip(out.transpose(1, 2, 0), 0, 1) * 255).round().astype(np.uint8), m


def swap(target: Image.Image, source: Image.Image, enlarge: Callable[[Image.Image], Image.Image] | None = None,
         everyone: bool = False) -> tuple[Image.Image, Image.Image]:
    """`target` with the face of the person in `source` (its biggest face) on its biggest face,
    or on every face with `everyone`. Returns the picture and where it changed (white).
    enlarge: draws a 128 px face 4x bigger (super-resolution), used when the face in the photo
    is bigger than the swapper draws it."""
    import cv2
    import numpy as np

    import faces

    src = source.convert("RGB")
    found = faces.find(src)
    if not found:
        raise SwapError("yüz fotoğrafında yüz bulamadım; yüzün önden ve net göründüğü bir fotoğraf seç")
    latent = identity(np.asarray(src), found[0].get("kps"))

    rgb = np.asarray(target.convert("RGB"))
    targets = faces.find(target)
    if not targets:
        raise SwapError("düzenlenen fotoğrafta yüz bulamadım")
    h, w = rgb.shape[:2]
    out = rgb.astype(np.float32)
    changed = np.zeros((h, w), dtype=np.float32)
    for face in targets if everyone else targets[:1]:
        drawn, m = _draw(rgb, face.get("kps"), latent)
        size = SIZE
        if enlarge is not None and max(face["w"], face["h"]) > SIZE * 1.2:
            drawn = np.asarray(enlarge(Image.fromarray(drawn)).convert("RGB"))
            m = m * (drawn.shape[0] / SIZE)
            size = drawn.shape[0]
        back = cv2.invertAffineTransform(m)
        placed = cv2.warpAffine(drawn, back, (w, h), flags=cv2.INTER_LANCZOS4, borderValue=0.0)
        # The square's edges (hair, background) blend away: only the middle of the face counts.
        inner = np.zeros((size, size), dtype=np.uint8)
        k = max(1, size // 16)
        inner[k:size - k, k:size - k] = 255
        mask = cv2.warpAffine(inner, back, (w, h), borderValue=0)
        ys, xs = np.nonzero(mask > 20)
        if not len(ys):
            continue
        reach = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
        mask = cv2.erode(mask, np.ones((max(reach // 10, 5),) * 2, np.uint8))
        blur = max(reach // 20, 3)
        mask = cv2.GaussianBlur(mask, (2 * blur + 1, 2 * blur + 1), 0).astype(np.float32) / 255.0
        out = out * (1 - mask[..., None]) + placed.astype(np.float32) * mask[..., None]
        changed = np.maximum(changed, mask)
    picture = Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8))
    return picture, Image.fromarray((changed * 255).astype(np.uint8))
