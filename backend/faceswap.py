"""Puts the face of the person in one photo on the person in another (face swap).

Models, downloaded the first time (about 450 MB, into backend/models/, checked by SHA-256),
from FaceFusion's model assets (github.com/facefusion/facefusion-assets):
- inswapper_128_fp16.onnx: draws a face, 128x128, with the identity it is given, in the pose,
  light and expression of the face it replaces. By InsightFace (Jia Guo, Jiankang Deng et al.).
- arcface_w600k_r50.onnx: reads a face's identity (512 numbers). InsightFace's ArcFace.
- 2dfan4.onnx (about 100 MB, fetched the first time it is needed, optional): 68 points of a
  face (jaw, brows, eyes, nose, lips), so a head drawn again keeps the old one's pose and
  expression. FAN by Adrian Bulat and Georgios Tzimiropoulos (face-alignment, BSD-3-Clause).
- xseg_1.onnx (about 70 MB, fetched the first time it is needed, optional): which pixels of a
  face are the face and which are in front of it (a hand, a phone, a microphone), so what is
  in front is kept. XSeg from DeepFaceLab, as converted by FaceFusion; GPL-3.0.
- bisenet_resnet_34.onnx (about 94 MB, fetched the first time it is needed, optional): the
  parts of a face (skin, eyes, glasses, hair...), so glasses the person does not wear are
  taken off the face they go on. BiSeNet by yakhyo/face-parsing (code MIT; the weights are
  trained on CelebAMask-HQ, for non-commercial use only).
InsightFace releases these models for non-commercial use only: fine for personal memes, not
for an app that is sold. Both run with onnxruntime on the processor (a 128 px face is fast).

The faces are found and their five points (eyes, nose, mouth corners) given by faces.find; each
face is turned upright and scaled to the size the models were trained on, by those points.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Any, Callable, NamedTuple

from PIL import Image

import fetch

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
ASSETS = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/"
MODELS = {
    "swapper": ("inswapper_128_fp16.onnx", "c4eccca86ad177586c85c28bf1a64a9d9ed237e283a15818d831f7facfd3f420", 277680829),
    "identity": ("arcface_w600k_r50.onnx", "f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1", 174388474),
}
# Fetched only when needed; the swap works without them.
EXTRA = {
    "points": ("2dfan4.onnx", "678c6fa539d52335a31c980feefdf4a6e02d781d83dce00af8a894f114557285", 97904803),
    "parsing": ("bisenet_resnet_34.onnx", "4a0b8c958a3c938913bd06a8365dbb3c8761afba6ecbf0d14b3b1f77eb230c96", 93632546),
    "occlusion": ("xseg_1.onnx", "c4d1498b8a03b5fe2a3a5d2ef2a0402ab03bd51edaf5b2d8d5fb764702a97dd3", 70324286,
                  "https://github.com/facefusion/facefusion-assets/releases/download/models-3.1.0/"),
    # The second judge of likeness (judge_id): SFace (MobileFaceNet, OpenCV Zoo, Apache-2.0),
    # another network trained another way than the ArcFace the swapper writes its faces for.
    "judge": ("face_recognition_sface_2021dec.onnx", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
              38696353, "https://huggingface.co/opencv/face_recognition_sface/resolve/3d7082438a6e4551e840c9b2bb60b71e8da4b524/"),
}
# Where ArcFace expects the five points in its 112x112 face (InsightFace's template).
TEMPLATE = ((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041))
SIZE = 128  # the swapper's face

_cache: dict[str, Any] = {}
loads = 0  # how often the swapper's models were loaded in this process (local_ai.timing)
_extra_missing: set[str] = set()


class SwapError(RuntimeError):
    """A face swap that cannot be done, in words for the user."""


def available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("onnxruntime", "onnx", "cv2"))


def path(kind: str) -> str:
    return os.path.join(DIR, {**MODELS, **EXTRA}[kind][0])


def missing() -> list[str]:
    return [k for k in MODELS if not os.path.isfile(path(k))]


def download(note: Callable[[str], None] | None = None, kinds: list[str] | None = None) -> None:
    """Fetches the models that are not here yet (MODELS, or `kinds`); a file is kept only if its
    checksum is right."""
    for kind in missing() if kinds is None else [k for k in kinds if not os.path.isfile(path(k))]:
        name, sha, size, *where = {**MODELS, **EXTRA}[kind]
        if note:
            note(f"{name} ({size // 1_000_000} MB, bir kez indirilir)")
        try:
            fetch.fetch((where[0] if where else ASSETS) + name, path(kind), sha, size, note)
        except fetch.FetchError as e:
            if e.broken:
                raise SwapError("indirilen yüz değiştirme modeli bozuk çıktı; yeniden dene") from e
            raise SwapError(f"yüz değiştirme modeli indirilemedi; internet bağlantını kontrol et ({e})") from e



def _cores() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def _models() -> tuple[Any, Any, Any]:
    """The two sessions and the swapper's identity matrix (the last weight in its file, which
    turns an ArcFace identity into the one the swapper reads)."""
    if "swapper" not in _cache:
        global loads
        loads += 1
        import onnx
        import onnxruntime as ort
        from onnx import numpy_helper

        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = _cores()  # one core left for the rest of the computer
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


def face_id(rgb: Any, kps: Any) -> Any:
    """The face's identity as ArcFace reads it: 512 numbers, unit length."""
    import cv2
    import numpy as np

    _, reader, _ = _models()
    face = cv2.warpAffine(rgb, _matrix(kps, 112), (112, 112), borderValue=0.0)
    blob = ((face.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
    emb = reader.run(None, {reader.get_inputs()[0].name: blob})[0][0]
    return (emb / np.linalg.norm(emb)).astype(np.float32)


def judge_id(rgb: Any, kps: Any) -> Any | None:
    """The face's identity as the second judge (SFace) reads it: unit length; None when that
    model can't be had. The swapper writes each face for ArcFace's reading (face_id), so
    ArcFace finds its own work alike more readily than a person would; SFace was not part of
    making the face, so where the two disagree the likeness is in doubt."""
    import cv2
    import numpy as np

    model = _extra_model("judge")
    if model is None or kps is None:
        return None
    face = cv2.warpAffine(rgb, _matrix(kps, 112), (112, 112), borderValue=0.0)  # the same five-point lining up
    blob = face.astype(np.float32).transpose(2, 0, 1)[None]  # RGB 0-255, as OpenCV's FaceRecognizerSF feeds it
    emb = model.run(None, {model.get_inputs()[0].name: blob})[0].reshape(-1)
    return (emb / np.linalg.norm(emb)).astype(np.float32)


def identity(rgb: Any, kps: Any) -> Any:
    """The face's identity, as the swapper reads it (unit length)."""
    return _latent(face_id(rgb, kps))


def _latent(who: Any) -> Any:
    """An identity (face_id) as the swapper reads it (unit length)."""
    import numpy as np

    _, _, emap = _models()
    latent = who @ emap
    return (latent / np.linalg.norm(latent)).astype(np.float32)[None]


MORE_PHOTOS = 4  # more photos of the same person, beside the face's own


def who(source: Image.Image, face: dict[str, Any], more: list[Image.Image] | None = None,
        read: Callable[[Any, Any], Any] | None = None) -> Any:
    """The identity (face_id) of `face` in `source`, together with the biggest face in each of
    `more` (other photos of the same person, at most MORE_PHOTOS): their mean, unit length.
    One photo carries its light, angle and expression into the identity; several average
    those away. A photo in `more` without a face, or of someone else (not alike to the face
    at all), is left out."""
    import numpy as np

    import faces

    read = read or face_id  # ArcFace, unless the second judge reads it (judge_who)
    own = read(np.asarray(source.convert("RGB")), face.get("kps"))
    found = [own]
    for photo in (more or [])[:MORE_PHOTOS]:
        rgb = np.asarray(photo.convert("RGB"))
        seen = [f for f in faces.find(photo.convert("RGB")) if f.get("kps") is not None]
        if not seen:
            continue
        biggest = max(seen, key=lambda f: f["w"] * f["h"])
        other = read(rgb, biggest["kps"])
        if float(other @ own) > SAME_PERSON:
            found.append(other)
    mean = np.mean(found, axis=0)
    return (mean / np.linalg.norm(mean)).astype(np.float32)


SMALL_FACE = 90  # px: a face smaller than this in the face photo gives little to go by
DARK_FACE = 70  # mean lightness (0-255) of a face too dark to show its features
TURNED = 0.35  # a face turned this much (see turn) shows one cheek and hides the other


def advise(target: Image.Image, source: Image.Image, person: str | None = None,
           source_person: str | None = None, more: bool = False) -> list[str]:
    """What would make a better result (in the app's words): a face photo whose face is small,
    dark, or turned to the side (the identity is read from it; the face it goes on keeps its
    own pose whichever way the photo's face looks). more: other photos of the person are
    given too, so one turned face matters less."""
    import cv2
    import numpy as np

    src, _ = _faces(target, source, person, source_person)
    said = []
    if max(src["w"], src["h"]) < SMALL_FACE:
        said.append("Yüz fotoğrafındaki yüz küçük; yüzün daha yakından çekildiği bir fotoğraf daha iyi sonuç verir.")
    rgb = np.asarray(source.convert("RGB"))
    x0, y0 = max(0, round(src["x"])), max(0, round(src["y"]))
    box = rgb[y0:round(src["y"] + src["h"]), x0:round(src["x"] + src["w"])]
    if box.size and cv2.cvtColor(np.ascontiguousarray(box), cv2.COLOR_RGB2LAB)[..., 0].mean() < DARK_FACE:
        said.append("Yüz fotoğrafı karanlık; daha aydınlık bir fotoğraf daha iyi sonuç verir.")
    if not more and src.get("kps") is not None and abs(turn(src["kps"])) > TURNED:
        said.append("Yüz fotoğrafında yüz yana dönük; önden çekilmiş bir fotoğraf ya da aynı kişinin birkaç "
                    "fotoğrafı (“+ Aynı kişi”) daha iyi sonuç verir.")
    return said


HEAD_TURN_GAP = 0.3  # eye distances (see turn): a head this differently turned does not sit its new neck
HEAD_FRONT = 0.15  # turned less than this, a face looks at the camera (photo_facts.FRONT)


def head_pose_gap(target: Image.Image, source: Image.Image, person: str | None = None,
                  source_person: str | None = None) -> str | None:
    """For a head swap (head): the head is carried as its photo shows it, not mirrored nor
    turned, so a face looking the other way from the one it replaces, or turned much more or
    less, looks off on its new neck. Then the words that say so (and that a face swap, which
    keeps the photo's pose, may fit better); None when they look alike enough or a face's
    points are missing. Measured only (the face finder): nothing is changed."""
    src, targets = _faces(target, source, person, source_person)
    if src.get("kps") is None or not targets or targets[0].get("kps") is None:
        return None
    a, b = turn(src["kps"]), turn(targets[0]["kps"])
    opposite = min(abs(a), abs(b)) >= HEAD_FRONT and a * b < 0
    if not opposite and abs(a - b) < HEAD_TURN_GAP:
        return None
    return ("Kafa fotoğrafındaki yüz " + ("öbür yöne bakıyor" if opposite else "bu fotoğraftaki yüzden çok farklı dönük")
            + "; kafa olduğu gibi taşındığı için yeni boynuna yamuk oturabilir. Yüz değiştirme (“yüzümü koy”) bu "
            "fotoğrafın duruşunu korur, bu durumda daha uygun olabilir.")


# The two judges' raw likeness (cosine) on one scale, 0-100: 0 is as alike as strangers come
# (the 95th percentile of two different people), 100 as alike as two ordinary photos of one
# person (their median). Measured on 600 LFW verification pairs (labelled same/different
# people), one photo clean and the other degraded as a meme is (shrunk and enlarged again,
# grain, JPEG), at three amounts of the face's fine detail (face_detail; medians 3.21 clean,
# 1.99 halved, 1.57 quartered): (detail, same-person median, stranger 95th percentile). Raw
# numbers mislead side by side: SFace gives strangers about 0.23, ArcFace about 0.11; both tell
# the same person from a stranger 98-99% of the time at every level.
CALIBRATION = {
    "arcface": ((1.57, 0.544, 0.127), (1.99, 0.644, 0.114), (3.21, 0.670, 0.107)),
    "sface": ((1.57, 0.530, 0.214), (1.99, 0.642, 0.230), (3.21, 0.664, 0.242)),
}
LOW_DETAIL = 1.75  # face_detail below this (between halved and quartered): no judge is sure
# The judges, scaled, apart by more than this: the likeness is in doubt (ArcFace finds the
# swapper's faces alike readily, since they are written for its reading).
DOUBT = 25


def face_detail(rgb: Any, kps: Any) -> float:
    """How much fine detail the face has, as lined up for the judges (112 px): the mean
    difference from itself halved and enlarged again, in the middle of the face. About 3 for a
    clean photo, 2 when it was halved, 1.5 quartered; grain adds a little."""
    import cv2
    import numpy as np

    grey = cv2.cvtColor(cv2.warpAffine(rgb, _matrix(kps, 112), (112, 112)), cv2.COLOR_RGB2GRAY).astype(np.float32)
    soft = cv2.resize(cv2.resize(grey, (56, 56), interpolation=cv2.INTER_AREA), (112, 112), interpolation=cv2.INTER_LINEAR)
    return float(np.abs(grey - soft)[20:100, 20:100].mean())


def scaled(cosine: float, judge: str, detail: float) -> float:
    """A judge's raw likeness on the common 0-100 scale (CALIBRATION), for a face with this
    much detail: a blurry face is held to what blurry faces of one person reach."""
    import numpy as np

    rows = CALIBRATION[judge]
    xs = [r[0] for r in rows]
    same = float(np.interp(detail, xs, [r[1] for r in rows]))
    stranger = float(np.interp(detail, xs, [r[2] for r in rows]))
    return float(np.clip(100 * (cosine - stranger) / (same - stranger), 0, 100))

# ArcFace's likeness of two photos of one person is mostly above 0.3; of two people, about 0.
SAME_PERSON = 0.15


# How many times the face is swapped, each time on the picture the last swap made (found and
# lined up again): one pass keeps much of the old face (on a blurry meme the new face read
# 0.60 alike to another photo of the person, by ArcFace); three reach 0.66, more add nothing.
# Drawing again only inside the swapper's own frame reached 0.62.
PASSES = 3


def _draw(rgb: Any, kps: Any, latent: Any, passes: int = 1) -> tuple[Any, Any]:
    """The new face, 128x128 RGB, and the transform it was drawn in."""
    import cv2
    import numpy as np

    swapper, _, _ = _models()
    m = _matrix(kps, SIZE)
    face = cv2.warpAffine(rgb, m, (SIZE, SIZE), borderValue=0.0)
    blob = (face.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    for _ in range(max(1, passes)):
        blob = np.clip(swapper.run(None, {"target": blob, "source": latent})[0], 0, 1).astype(np.float32)
    return (blob[0].transpose(1, 2, 0) * 255).round().astype(np.uint8), m


def _shape(size: int, grow: float = 1.0) -> Any:
    """The face's own shape in the upright face of `size` pixels (brows to chin, cheek to
    cheek, an oval): what is put on, so no square edge shows in the hair or the background."""
    import cv2
    import numpy as np

    k = size / SIZE
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(mask, (round(64 * k), round(70 * k)), (round(40 * grow * k), round(50 * grow * k)), 0, 0, 360, 255, -1)
    return mask


def _core(size: int) -> Any:
    """The middle of the face in the upright face of `size` pixels: brows to chin, the eyes'
    outer corners to each other's."""
    import cv2
    import numpy as np

    k = size / SIZE
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(mask, (round(64 * k), round(80 * k)), (round(36 * k), round(44 * k)), 0, 0, 360, 255, -1)
    return mask


def _soft(mask: Any) -> Any:
    """mask (0-255), its edge faded inwards by about a tenth of its size; 0-1 floats."""
    import cv2
    import numpy as np

    ys, xs = np.nonzero(mask > 127)
    if not len(ys):
        return np.zeros(mask.shape, dtype=np.float32)
    reach = int(np.sqrt(max(1, (ys.max() - ys.min()) * (xs.max() - xs.min()))))
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(reach // 12, 3),) * 2))
    blur = max(reach // 14, 2)
    return cv2.GaussianBlur(mask, (2 * blur + 1, 2 * blur + 1), 0).astype(np.float32) / 255.0


# Which face, by where it is in the photo: "left", "middle", "right" or "1".."10" (counted from
# the left); "" for the biggest.
PLACES = ("", "left", "middle", "right") + tuple(str(n) for n in range(1, 11))


def pick(found: list[dict[str, Any]], place: str | None, what: str) -> dict[str, Any]:
    """The face at `place` (see PLACES) among `found` (biggest first): counted from the left."""
    if not place:
        return found[0]
    row = sorted(found, key=lambda f: f["x"] + f["w"] / 2)
    if place == "left":
        return row[0]
    if place == "right":
        return row[-1]
    if place == "middle":
        if len(row) < 3:
            raise SwapError(f"{what} {len(row)} yüz var, ortada biri yok; soldaki ya da sağdaki diye yaz")
        return row[len(row) // 2]
    n = int(place)
    if n > len(row):
        raise SwapError(f"{what} {len(row)} yüz var, {n}. yüz yok")
    return row[n - 1]


def _faces(target: Image.Image, source: Image.Image, person: str | None = None,
           source_person: str | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The face taken from `source` (the biggest, or the one at source_person) and the faces
    to change in `target`: all of them, the one at `person` first (the biggest without it)."""
    import faces

    found = faces.find(source.convert("RGB"))
    if not found:
        raise SwapError("yüz fotoğrafında yüz bulamadım; yüzün önden ve net göründüğü bir fotoğraf seç")
    targets = faces.find(target)
    if not targets:
        raise SwapError("düzenlenen fotoğrafta yüz bulamadım")
    src = pick(found, source_person, "yüzü alınacak fotoğrafta")
    if person:
        chosen = pick(targets, person, "fotoğrafta")
        targets = [chosen] + [f for f in targets if f is not chosen]
    return src, targets


def swap(target: Image.Image, source: Image.Image, enlarge: Callable[[Image.Image], Image.Image] | None = None,
         everyone: bool = False, person: str | None = None,
         source_person: str | None = None, passes: int | None = None,
         more: list[Image.Image] | None = None) -> tuple[Image.Image, Image.Image]:
    """`target` with the identity of the person in `source` (its biggest face) drawn on its
    biggest face (the one at `person`, see PLACES), or on every face with `everyone`: the target's pose, expression and light
    stay. Returns the picture and where it changed (white).
    enlarge: draws a 128 px face 4x bigger (super-resolution), used when the face in the photo
    is bigger than the swapper draws it. The face is swapped PASSES times, each on the last
    result, so more of the old face goes (`passes` times when given). more: other photos of
    the same person (see who)."""
    import numpy as np

    src_face, _ = _faces(target, source, person, source_person)
    latent = _latent(who(source, src_face, more))
    picture, changed = _swap_once(target, source, enlarge, everyone, person, source_person, latent)
    for _ in range((PASSES if passes is None else passes) - 1):
        try:
            picture, again = _swap_once(picture, source, enlarge, everyone, person, source_person, latent)
        except SwapError:
            break  # the new face not found again: keep what there is
        changed = Image.fromarray(np.maximum(np.asarray(changed), np.asarray(again)))
    return picture, changed


def _swap_once(target: Image.Image, source: Image.Image, enlarge: Callable[[Image.Image], Image.Image] | None,
               everyone: bool, person: str | None, source_person: str | None, latent: Any) -> tuple[Image.Image, Image.Image]:
    import cv2
    import numpy as np

    _, targets = _faces(target, source, person, source_person)
    rgb = np.asarray(target.convert("RGB"))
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
        inner = cv2.warpAffine(_shape(size, 0.8), back, (w, h), borderValue=0)
        # The face as light as the skin around it (neck, ears), and as sharp as the photo.
        ring = cv2.warpAffine(_shape(size, 1.35), back, (w, h), borderValue=0) & ~cv2.warpAffine(_shape(size, 1.05), back, (w, h), borderValue=0)
        skin = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb), (30, 133, 70), (255, 185, 140)) & ring
        placed = _match_colour(placed, rgb, inner, skin if np.count_nonzero(skin) > 64 else inner, 0.5)
        placed = _match_sharpness(placed, rgb, inner)
        mask = _soft(cv2.warpAffine(_shape(size), back, (w, h), borderValue=0))
        out = out * (1 - mask[..., None]) + placed.astype(np.float32) * mask[..., None]
        changed = np.maximum(changed, mask)
    picture = Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8))
    return picture, Image.fromarray((changed * 255).astype(np.uint8))


def _extra_model(kind: str) -> Any | None:
    """A model of EXTRA, downloaded the first time; None when it can't be had (then the work
    is done without it)."""
    if kind not in _cache:
        if kind in _extra_missing:
            return None
        try:
            download(kinds=[kind])
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.intra_op_num_threads = _cores()
            _cache[kind] = ort.InferenceSession(path(kind), options, providers=["CPUExecutionProvider"])
        except Exception:  # no internet, or onnxruntime refuses it
            _extra_missing.add(kind)  # not again until the app restarts: each try waits on the network
            return None
    return _cache[kind]


def _points_model() -> Any | None:
    return _extra_model("points")


def _occlusion_model() -> Any | None:
    return _extra_model("occlusion")


def _parsing_model() -> Any | None:
    return _extra_model("parsing")


PARSING_SIZE = 512  # the face as BiSeNet reads it, lined up as in FFHQ
FFHQ = ((0.37691676, 0.46864664), (0.62285697, 0.46912813), (0.50123859, 0.61331904),
        (0.39308822, 0.72541100), (0.61150205, 0.72490465))
GLASSES_LABEL = 6  # of BiSeNet's 19 parts of a face (CelebAMask-HQ)
GLASSES_MIN = 0.004  # of the read face: fewer pixels of glasses than this is a mistake


def glasses(photo: Image.Image, place: str | None = None) -> Image.Image | None:
    """Where the glasses of the biggest face in `photo` (the one at `place`, see PLACES) are
    (white, a little wider), or None when it wears none, or without the model. BiSeNet reads
    a sharp face well; on a blurry one it may see no glasses (the head drawn again then keeps
    them off anyway)."""
    import cv2
    import numpy as np

    import faces

    found = [f for f in faces.find(photo.convert("RGB")) if f.get("kps") is not None]
    if not found:
        return None
    face = pick(found, place, "fotoğrafta") if place else max(found, key=lambda f: f["w"] * f["h"])
    model = _parsing_model()
    if model is None:
        return None
    rgb = np.asarray(photo.convert("RGB"))
    m, _ = cv2.estimateAffinePartial2D(np.array(face["kps"], dtype=np.float32), np.array(FFHQ, dtype=np.float32) * PARSING_SIZE,
                                       method=cv2.LMEDS)
    if m is None:
        return None
    crop = cv2.warpAffine(rgb, m, (PARSING_SIZE, PARSING_SIZE), borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255
    blob = ((crop - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)).transpose(2, 0, 1)[None].astype(np.float32)
    parts = model.run(None, {model.get_inputs()[0].name: blob})[0][0].argmax(0)
    on = (parts == GLASSES_LABEL).astype(np.uint8) * 255
    if np.count_nonzero(on) < GLASSES_MIN * PARSING_SIZE * PARSING_SIZE:
        return None
    on = cv2.dilate(on, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    back = cv2.warpAffine(on, cv2.invertAffineTransform(m), (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
    return Image.fromarray(np.where(back > 127, 255, 0).astype(np.uint8))


BEARD_DARK = 30.0  # Lab L: this much darker than the cheeks, under the nose, is a beard
BEARD_MIN = 0.25  # of the eye distance squared: less beard than this is a shadow, not a beard
BEARD_DOWN = 0.65  # how far below the mouth (in eyes-to-mouth heights) a beard is looked for
BEARD_CHIN = 0.5  # this much of the chin itself (just under the mouth) dark: a beard, not a shadow or a shirt


def beard(photo: Image.Image, place: str | None = None) -> Image.Image | None:
    """Where the beard and moustache of the biggest face in `photo` (the one at `place`, see
    PLACES) are (white, a little wider), or None when it has none. Measured, no model: under
    the nose, round the mouth and down past the chin (BEARD_DOWN), as wide as the jaw, what is
    BEARD_DARK darker than the cheeks; the lips and the open mouth are not. Stubble is lighter
    than that and is no beard, and so is a dark patch (a shadow, the shirt under the chin)
    while the chin itself, just under the mouth, is skin (BEARD_CHIN); only what joins the
    dark chin is taken."""
    import cv2
    import numpy as np

    import faces

    found = [f for f in faces.find(photo.convert("RGB")) if f.get("kps") is not None]
    if not found:
        return None
    face = pick(found, place, "fotoğrafta") if place else max(found, key=lambda f: f["w"] * f["h"])
    kps = np.asarray(face["kps"], dtype=np.float64)
    rgb = np.asarray(photo.convert("RGB"))
    light = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    span = max(4.0, float(np.linalg.norm(kps[1] - kps[0])))
    eyes, up, right, height = _face_frame(kps)
    h, w = light.shape
    yy, xx = np.mgrid[:h, :w]
    above = (xx - eyes[0]) * up[0] + (yy - eyes[1]) * up[1]
    across = (xx - eyes[0]) * right[0] + (yy - eyes[1]) * right[1]
    mouth = (kps[3] + kps[4]) / 2
    mouth_above = float((mouth - eyes) @ up)
    nose_above = float((kps[2] - eyes) @ up)
    # The cheeks: below each eye, half way to the mouth's height, a little to the outside.
    cheeks = np.zeros((h, w), bool)
    for eye, side in ((kps[0], -1), (kps[1], 1)):
        at = eye - up * height * 0.5 + right * side * span * 0.1
        cheeks |= (xx - at[0]) ** 2 + (yy - at[1]) ** 2 < (span * 0.18) ** 2
    if np.count_nonzero(cheeks) < 8:
        return None
    skin = float(np.median(light[cheeks]))
    # Round the lower face: from under the nose down past the chin, as wide as the jaw.
    centre = mouth_above
    reach_down = height * BEARD_DOWN
    reach_up = (nose_above - height * 0.12) - mouth_above  # up to just under the nose
    tall = np.where(above < centre, reach_down, max(1.0, reach_up))
    lower = ((across - float((mouth - eyes) @ right)) / (span * 1.05)) ** 2 + ((above - centre) / tall) ** 2 < 1
    lips = np.zeros((h, w), np.uint8)
    wide = float(np.linalg.norm(kps[4] - kps[3]))
    angle = float(np.degrees(np.arctan2(kps[4][1] - kps[3][1], kps[4][0] - kps[3][0])))
    cv2.ellipse(lips, (round(mouth[0]), round(mouth[1])), (max(1, round(wide * 0.6)), max(1, round(wide * 0.3))),
                angle, 0, 360, 1, -1)
    dark = lower & (light < skin - BEARD_DARK) & (lips == 0)
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    off = across - float((mouth - eyes) @ right)
    chin = (np.abs(off) < span * 0.35) & (above < mouth_above - height * 0.15) & (above > mouth_above - height * 0.5)
    if not chin.any() or dark[chin].mean() < BEARD_CHIN:
        return None
    count, parts = cv2.connectedComponents(dark)
    joined = [n for n in np.unique(parts[chin & (dark > 0)]) if n > 0]
    dark = np.isin(parts, joined).astype(np.uint8)
    if np.count_nonzero(dark) < BEARD_MIN * span * span:
        return None
    grow = max(1, round(span * 0.08))
    dark = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
    return Image.fromarray((dark > 0).astype(np.uint8) * 255)


SKIN_LABEL, HAIR_LABEL = 1, 17  # BiSeNet's skin and hair (CelebAMask-HQ's order, as GLASSES_LABEL)
HAIR_MIN = 0.02  # of the read face: less hair than this is no hair to take (bald, or a hat)
HAIR_ZOOM = 0.7  # read again this much smaller when the hair runs past the read face's edge
HAIR_TINT = 0.5  # how far the hair's colour goes to this photo's light (the brightness all the way)
HAIR_EDGE = 0.12  # of the eye distance: the hair's edge drawn by the model, so it sits in the photo
HAIR_HOLE = 15  # beside the face, lighter than its middle by this (0-255): the old background, not hair
HAIR_GREY = 8.0  # ...and no more coloured than this (Lab a/b distance): a grey or white wall, not an ear
HAIR_GAIN = (0.35, 2.5)  # the light of the hair's photo brought at most this far to this one's
# Short hair reaches no lower than this (face heights, eyes to mouth, below the eyes): in a
# mirror selfie the parser took a dark strand down the neck for hair.
HAIR_LOWEST = 0.8


def _face_frame(kps: Any) -> tuple[Any, Any, Any, float]:
    """The face's eyes (middle), its up (eyes from the mouth) and right, as unit vectors, and
    its height (eyes to mouth): unlike the eyes' distance, that hardly changes as a head turns."""
    import numpy as np

    k = np.asarray(kps, dtype=np.float64)
    eyes, mouth = (k[0] + k[1]) / 2, (k[3] + k[4]) / 2
    height = max(2.0, float(np.linalg.norm(eyes - mouth)))
    up = (eyes - mouth) / height
    return eyes, up, np.array([-up[1], up[0]]), height


def _parts(rgb: Any, kps: Any, zoom: float = 1.0) -> tuple[Any, Any] | None:
    """The face at kps read by BiSeNet: (the 2x3 matrix photo -> the read face, its parts
    PARSING_SIZE square, one label each), or None without the model. zoom < 1: the face read
    smaller, more of what is round it (hair) in the read square."""
    import cv2
    import numpy as np

    model = _parsing_model()
    if model is None:
        return None
    size = PARSING_SIZE
    spot = (np.array(FFHQ, dtype=np.float32) - 0.5) * zoom + 0.5
    m, _ = cv2.estimateAffinePartial2D(np.array(kps, dtype=np.float32), spot * size, method=cv2.LMEDS)
    if m is None:
        return None
    crop = cv2.warpAffine(rgb, m, (size, size), borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255
    blob = ((crop - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)).transpose(2, 0, 1)[None].astype(np.float32)
    return m, model.run(None, {model.get_inputs()[0].name: blob})[0][0].argmax(0)


def _part_in_photo(rgb: Any, kps: Any, label: int) -> Any | None:
    """Where the face's part `label` is in the photo (bool, the photo's size), read once more
    smaller (HAIR_ZOOM) when it runs past the read square's edge (big hair); None without the model."""
    import cv2
    import numpy as np

    got = None
    for zoom in (1.0, HAIR_ZOOM):
        read = _parts(rgb, kps, zoom)
        if read is None:
            return None
        m, parts = read
        on = (parts == label).astype(np.uint8) * 255
        back = cv2.warpAffine(on, cv2.invertAffineTransform(m), (rgb.shape[1], rgb.shape[0]), flags=cv2.INTER_LINEAR,
                              borderValue=0) > 127
        got = back if got is None else got | back
        edge = np.concatenate([on[0], on[-1], on[:, 0], on[:, -1]])
        if np.count_nonzero(edge) < 0.02 * edge.size:
            break
    return got


def hair_in(photo: Image.Image, long: bool = False) -> tuple[Any, Any, Any] | None:
    """The hair of the biggest face in `photo`: (its RGB, the hair (bool), the face's kps), or
    None when no face, no model or (nearly) no hair is found. Only the hair joined to the
    head; short hair (not `long`) no lower than HAIR_LOWEST."""
    import numpy as np

    import faces

    found = [f for f in faces.find(photo.convert("RGB")) if f.get("kps") is not None]
    if not found:
        return None
    face = max(found, key=lambda f: f["w"] * f["h"])
    rgb = np.asarray(photo.convert("RGB"))
    hair = _part_in_photo(rgb, face["kps"], HAIR_LABEL)
    span = float(np.linalg.norm(np.subtract(face["kps"][1], face["kps"][0])))
    # The read face is about 4.4 eye distances wide (FFHQ): hair measured against it.
    if hair is None or np.count_nonzero(hair) < HAIR_MIN * (span * 4.4) ** 2:
        return None
    import cv2

    eyes, up, _, height = _face_frame(face["kps"])
    if not long:
        yy, xx = np.mgrid[:hair.shape[0], :hair.shape[1]]
        hair &= ((xx - eyes[0]) * up[0] + (yy - eyes[1]) * up[1]) > -HAIR_LOWEST * height
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hair.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    hair = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))  # the head's hair, not specks round it
    return rgb, hair, np.array(face["kps"], dtype=np.float64)


# The hair's size from the faces' heights (eyes to mouth), moved at most this share towards
# what their widths say (cheek to cheek, face_width): a head nodding (pitch) shortens its face
# and shrank or grew the hair with it; a narrower or wider face than the hair's own took a
# head-sized hair the wrong size. Narrow: widths also shrink as a head turns.
HAIR_WIDE = 0.15


def face_width(rgb: Any, kps: Any) -> float | None:
    """How wide the face at kps is (pixels), cheek to cheek between the eyes and the mouth,
    across the face (its skin, BiSeNet); None without the model or too little skin."""
    import numpy as np

    skin = _part_in_photo(rgb, kps, SKIN_LABEL)
    if skin is None:
        return None
    eyes, up, right, height = _face_frame(kps)
    ys, xs = np.nonzero(skin)
    rel = np.stack([xs - eyes[0], ys - eyes[1]], 1)
    u = rel @ up
    band = (u < 0) & (u > -height)  # between the eyes and the mouth: the cheeks, not the neck
    if np.count_nonzero(band) < 50:
        return None
    a = rel[band] @ right
    width = float(np.percentile(a, 97) - np.percentile(a, 3))
    return width if width > height * 0.5 else None


def _hair_scale(s_height: float, t_height: float, widths: tuple[float | None, float | None] | None) -> float:
    """The hair's scale: by the faces' heights, moved towards their widths' ratio by no more
    than HAIR_WIDE either way."""
    import numpy as np

    scale = t_height / s_height
    if widths is None or widths[0] is None or widths[1] is None or widths[0] <= 0:
        return scale
    by_width = widths[1] / widths[0]
    return float(np.clip(np.sqrt(scale * by_width), scale * (1 - HAIR_WIDE), scale * (1 + HAIR_WIDE)))


def _hair_matrix(src_hair: Any, src_kps: Any, kps: Any, widths: tuple[float | None, float | None] | None = None) -> Any:
    """2x3: the hair's photo -> this one. Sized and turned by the faces' height (eyes to
    mouth; with their widths, see _hair_scale), and the hair's middle (above the eyes) put over
    this face's middle: lined up by the eyes alone, a head turned in a selfie (to the phone)
    took its hair a face's width to the side."""
    import numpy as np

    s_eyes, s_up, s_right, s_height = _face_frame(src_kps)
    t_eyes, t_up, t_right, t_height = _face_frame(kps)
    ys, xs = np.nonzero(src_hair)
    rel = np.stack([xs - s_eyes[0], ys - s_eyes[1]], 1)
    top = rel[rel @ s_up > 0]
    middle = float(np.median((top if len(top) else rel) @ s_right))
    anchor = s_eyes + s_right * middle
    scale = _hair_scale(s_height, t_height, widths)
    # Rotation taking the hair photo's up to this face's up.
    cos, sin = float(s_up @ t_up), float(s_up[0] * t_up[1] - s_up[1] * t_up[0])
    rot = scale * np.array([[cos, -sin], [sin, cos]])
    return np.hstack([rot, (t_eyes - rot @ anchor)[:, None]])


def old_face_kps(photo: Image.Image, head: Head) -> Any | None:
    """The five points of the face in `photo` that `head` replaces (the one nearest the middle
    of its area), or None when no face is found or the area is empty."""
    import numpy as np

    import faces

    found = [f for f in faces.find(photo.convert("RGB")) if f.get("kps") is not None]
    area = np.asarray(head.area.convert("L")) > 127
    if not found or not area.any():
        return None
    ys, xs = np.nonzero(area)
    middle = np.array([xs.mean(), ys.mean()])
    face = min(found, key=lambda f: float(np.linalg.norm(np.mean(np.array(f["kps"])[:2], axis=0) - middle)))
    return np.array(face["kps"], dtype=np.float64)


def placed_hair(hair: tuple[Any, Any, Any], kps: Any, size: tuple[int, int], photo: Image.Image | None = None) -> Any:
    """Where put_hair puts the hair of `hair` (hair_in) on the face at kps, all of it (bool,
    `size` = (width, height)): before it is kept off the face. photo: the picture the face is
    in (its width read as put_hair reads it); without it, by the faces' heights alone."""
    import cv2
    import numpy as np

    src, src_hair, src_kps = hair
    widths = None if photo is None else (face_width(src, src_kps), face_width(np.asarray(photo.convert("RGB")), kps))
    m = _hair_matrix(src_hair, src_kps, kps, widths)
    return cv2.warpAffine(src_hair.astype(np.uint8) * 255, m, size, flags=cv2.INTER_LINEAR, borderValue=0) > 127


def hair_mask(picture: Image.Image, kps: Any) -> Any | None:
    """The hair round the face at kps in `picture` (bool, as hair_in reads it, all of it), or
    None without the model."""
    import numpy as np

    return _part_in_photo(np.asarray(picture.convert("RGB")), kps, HAIR_LABEL)


def hair_metrics(hair: Any, kps: Any) -> dict[str, float | None]:
    """The hair's shape round the face at kps, in numbers only (no picture, no place): all in
    face heights (eyes to mouth, see _face_frame) along the face's own across and up, so the
    same hair on the same pose reads the same at any size or tilt. area (face heights
    squared), width and height of the hair, top (how far above the eyes it reaches), low (its
    lowest point; below the eyes negative), across and up (its middle, from the eyes' middle).
    Without hair: area 0 and the rest None."""
    import numpy as np

    keys = ("width", "height", "top", "low", "across", "up")
    eyes, up, right, height = _face_frame(kps)
    ys, xs = np.nonzero(np.asarray(hair, dtype=bool))
    if not len(xs) or not np.all(np.isfinite([*eyes, *up, height])):
        return {"area": 0.0, **{k: None for k in keys}}
    rel = np.stack([xs - eyes[0], ys - eyes[1]], 1)
    a, u = rel @ right / height, rel @ up / height
    got = {"area": len(xs) / height ** 2, "width": float(np.ptp(a)), "height": float(np.ptp(u)),
           "top": float(u.max()), "low": float(u.min()), "across": float(a.mean()), "up": float(u.mean())}
    return {k: round(float(v), 3) for k, v in got.items()}


def hair_pose(src_kps: Any, kps: Any) -> dict[str, float | None]:
    """How differently the hair's face and the face it goes on are posed: turn (see turn) of
    each and their gap, and the tilt (roll) between them in degrees. The nod (pitch) is not
    read from five points: None, not a guess."""
    import numpy as np

    _, s_up, _, _ = _face_frame(src_kps)
    _, t_up, _, _ = _face_frame(kps)
    a, b = turn(src_kps), turn(kps)
    roll = float(np.degrees(np.arctan2(s_up[0] * t_up[1] - s_up[1] * t_up[0], float(s_up @ t_up))))
    return {"turn_source": round(a, 3), "turn_target": round(b, 3), "turn_gap": round(abs(a - b), 3),
            "roll_gap": round(roll, 1), "pitch_gap": None}


# Hair from a photo goes on a face turned no more than this apart from its own (eye distances,
# see turn). At 0.42 (a turned selfie's hair on a meme looking at the camera, ceket) the hair
# put on read as alike (ArcFace 0.85) and kept its curls; the model drawing it instead followed
# the old short hair, with a dark smear on the brow (0.82). Not measured above that: 0.5 leaves
# room past the one case seen, and below the near-profile faces jaw_guide leaves out (PROFILE).
HAIR_TURN_GAP = 0.5


def hair_turned_away(src_kps: Any, kps: Any) -> bool:
    """The hair's face and the face it would go on look different ways: to opposite sides
    (both turned, HEAD_FRONT), or turned HAIR_TURN_GAP apart. The hair is carried as its photo
    shows it, its side seen from the camera; on a face turned the other way (takım: 0.36
    against -0.23) its side lock hung beside the face and the hair's mass went off to one side
    (ArcFace 0.78; drawn by the model instead 0.83, the hair on the head)."""
    a, b = turn(src_kps), turn(kps)
    return (min(abs(a), abs(b)) >= HEAD_FRONT and a * b < 0) or abs(a - b) >= HAIR_TURN_GAP


HAIR_SAME = 8  # mean of R, G, B no further apart than this (0-255): a pixel as it was


def old_hair_left(old: Any, new: Any, photo: Image.Image, now: Image.Image, still: Any | None = None) -> dict[str, float | None]:
    """Of the old hair (`old`, bool) where the new hair (`new`) is not: the share left exactly
    as it was in `now` (HAIR_SAME), and the share still read as hair there (`still`, the hair in
    `now`; None when not read). None for both when no old hair lies outside the new."""
    import numpy as np

    out = np.asarray(old, bool) & ~np.asarray(new, bool)
    n = int(np.count_nonzero(out))
    if not n:
        return {"old_unchanged": None, "old_still_hair": None}
    diff = np.abs(np.asarray(now.convert("RGB"), np.float32) - np.asarray(photo.convert("RGB"), np.float32)).mean(axis=2)
    unchanged = float(np.count_nonzero(out & (diff <= HAIR_SAME)) / n)
    hair = None if still is None else float(np.count_nonzero(out & np.asarray(still, bool)) / n)
    return {"old_unchanged": round(unchanged, 3), "old_still_hair": None if hair is None else round(hair, 3)}


def _skin_light(rgb: Any, kps: Any) -> Any | None:
    """The mean colour (RGB, float) of the face's skin, or None when too little is seen."""
    import numpy as np

    skin = _part_in_photo(rgb, kps, SKIN_LABEL)
    if skin is None or np.count_nonzero(skin) < 50:
        return None
    return rgb[skin].astype(np.float64).mean(axis=0)


KEEP_HAIR_ROOM = 0.15  # "saçım kalsın": how far past the face's outline (eye distances) the head is drawn
# "saçım kalsın": the forehead (brows too) from this far (eye distances) above where the face
# fades out is the photo's: drawn, it got the person's own fringe (dark curls just over the
# brows, smeared into a dark band by the later steps), so it is only coloured as the new face.
KEEP_FOREHEAD = -0.2


def keep_photo_hair(photo: Image.Image, head: Head) -> tuple[Head, Image.Image, Image.Image] | None:
    """The hair already on the head in `photo` kept ("saçım kalsın"): only the face is the
    person's. Returns the head with its area cut to the face and the hair's edge (the rest of
    the oval is the photo's: drawn into, the model gave the head new hair round the old), and
    the hair to keep as it is when the head is drawn again (white; its edge, HAIR_EDGE, is
    left to the model so the new face meets it), with the forehead above the brows, and that
    forehead alone (white; see forehead_as_face). None when the old face, the parsing model or
    the hair is not found (the head is then drawn as usual)."""
    import cv2
    import numpy as np

    kps = old_face_kps(photo, head)
    if kps is None:
        return None
    hair = hair_mask(photo, kps)
    span = max(4.0, float(np.linalg.norm(kps[1] - kps[0])))
    if hair is None or np.count_nonzero(hair) < HAIR_MIN * (span * 4.4) ** 2:
        return None
    face = np.zeros(hair.shape, np.uint8)
    if head.points is not None:  # below the brows the swapped face belongs
        cv2.fillConvexPoly(face, cv2.convexHull(np.round(head.points).astype(np.int32)), 1)
        hair = hair & (face == 0)
    edge = max(1, round(span * HAIR_EDGE))
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    keep = cv2.erode(hair.astype(np.uint8), disc(edge))
    area = np.asarray(head.area.convert("L")) > 127
    # The forehead and the brows (from just above the eyes, KEEP_FOREHEAD) are kept as the
    # photo's too, but for the hair's edge: drawn, the model gave them a fringe of the
    # person's own hair (dark curls) and left a pale strip of skin above the brows.
    eyes, up, right, _ = _face_frame(kps)
    yy, xx = np.mgrid[:hair.shape[0], :hair.shape[1]]
    above = (xx - eyes[0]) * up[0] + (yy - eyes[1]) * up[1]
    forehead = area & (above > span * (BELOW_TOP + KEEP_FOREHEAD)) & (cv2.dilate(hair.astype(np.uint8), disc(edge)) == 0)
    if head.points is not None:  # no wider than the face (not the oval's background beside it)
        across = (xx - eyes[0]) * right[0] + (yy - eyes[1]) * right[1]
        reach = (np.asarray(head.points, dtype=np.float64) - eyes) @ right
        forehead &= (across >= reach.min()) & (across <= reach.max())
    else:
        forehead[:] = False
    keep |= forehead.astype(np.uint8)
    # The face and a little room; the rest of the oval is the photo's.
    near = cv2.dilate(face, disc(max(1, round(span * KEEP_HAIR_ROOM)))) | cv2.dilate(hair.astype(np.uint8), disc(edge))
    if head.points is None:  # no outline of the face: all but the hair itself
        near = np.ones_like(face)
    # The forehead stays in the head (kept, not drawn): outside it the photo comes back as it
    # was at the end (settle_heads), and its colour (forehead_as_face) with it.
    area = (area & (near > 0)) | forehead
    return (head._replace(area=Image.fromarray(area.astype(np.uint8) * 255)), Image.fromarray(keep * 255),
            Image.fromarray(forehead.astype(np.uint8) * 255))


FOREHEAD_TINT = 20.0  # at most this far (Lab a and b) the kept forehead's colour goes to the new face's


def forehead_as_face(picture: Image.Image, head: Head, forehead: Image.Image) -> Image.Image:
    """"saçım kalsın": the photo's own forehead (kept, `forehead`) given the colour and light
    of the new face below it (the person's skin): the median Lab of the face (head.below)
    against the forehead's, all the way (L at most CHIN_MATCH, a and b FOREHEAD_TINT); its
    shape and texture stay. Nothing else changes."""
    import cv2
    import numpy as np

    rgb = np.asarray(picture.convert("RGB"))
    where = np.asarray(forehead.convert("L")) > 127
    face = np.asarray(head.below.convert("L")) > 230
    if np.count_nonzero(where) < 20 or np.count_nonzero(face) < 20:
        return picture
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    limits = (CHIN_MATCH, FOREHEAD_TINT, FOREHEAD_TINT)
    shift = [float(np.clip(np.median(lab[..., c][face]) - np.median(lab[..., c][where]), -m, m)) for c, m in enumerate(limits)]
    if max(abs(v) for v in shift) < 2:
        return picture
    soft = cv2.GaussianBlur(where.astype(np.float32), (0, 0), 2.0)
    for c in range(3):
        lab[..., c] = np.clip(lab[..., c] + shift[c] * soft, 0, 255)
    tinted = cv2.cvtColor(lab.round().astype(np.uint8), cv2.COLOR_LAB2RGB)
    return Image.fromarray(np.where((soft > 1e-3)[..., None], tinted, rgb))


def put_hair(picture: Image.Image, photo: Image.Image, hair: tuple[Any, Any, Any], head: Head) -> tuple[Image.Image, Head, Image.Image] | None:
    """The hair of another photo (hair_in) on `head` in `picture`: lined up by the face (see
    _hair_matrix) on the face that was there in `photo`, lit as this photo
    (the skins' light compared: the brightness all the way, the colour HAIR_TINT), kept off
    the face itself (that is the swap's). Returns the picture with the hair on, the head with
    its area grown to take all of the hair in, and the hair to keep as it is when the head is
    drawn again (white; its edge, HAIR_EDGE, is left to the model so it sits in the photo).
    None when the old face is not found or the hair lands on nothing."""
    import cv2
    import numpy as np

    src, src_hair, src_kps = hair
    old = np.asarray(photo.convert("RGB"))
    area = np.asarray(head.area.convert("L")) > 127
    kps = old_face_kps(photo, head)
    if kps is None:
        return None
    span = max(4.0, float(np.linalg.norm(kps[1] - kps[0])))
    m = _hair_matrix(src_hair, src_kps, kps, (face_width(src, src_kps), face_width(old, kps)))
    size = (picture.width, picture.height)
    moved = cv2.warpAffine(src, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    on = cv2.warpAffine(src_hair.astype(np.uint8) * 255, m, size, flags=cv2.INTER_LINEAR, borderValue=0) > 127
    if head.points is not None:  # not over the face: below the brows the swapped face belongs
        hull = np.zeros(on.shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.round(head.points).astype(np.int32)), 1)
        on &= hull == 0
    if np.count_nonzero(on) < 20:
        return None
    theirs, ours = _skin_light(src, src_kps), _skin_light(old, kps)
    if theirs is not None and ours is not None:
        gain = np.clip(ours / np.maximum(theirs, 1.0), *HAIR_GAIN)
        light = float(np.clip(ours.mean() / max(theirs.mean(), 1.0), *HAIR_GAIN))
        moved = moved * (light * (gain / light) ** HAIR_TINT)
    alpha = cv2.GaussianBlur(on.astype(np.float32), (0, 0), max(1.0, span * 0.03))[..., None]
    out = np.asarray(picture.convert("RGB"), dtype=np.float32) * (1 - alpha) + np.clip(moved, 0, 255) * alpha
    if head.points is not None:
        # Beside the face (temples, ears) where the new hair does not reach, the old head is
        # left; where it is lighter than the new face (a wall seen by the ear: a full-length
        # selfie's short hair), the model, drawing lightly, made a white blotch of it, ringed by
        # the new hair. That is given the hair's colour first, so it is drawn as hair; darker
        # (the old hair or beard) it is left, as it reads as hair already; and so is anything of
        # colour (a lit ear, of skin): only a grey or white wall is a hole.
        eyes, _, right, _ = _face_frame(kps)
        yy, xx = np.mgrid[:on.shape[0], :on.shape[1]]
        across = (xx - eyes[0]) * right[0] + (yy - eyes[1]) * right[1]
        reach = (np.asarray(head.points, dtype=np.float64) - eyes) @ right
        grey = out.mean(axis=2)
        face, solid = hull > 0, on & (alpha[..., 0] > 0.9)
        gap = area & ((across < reach.min()) | (across > reach.max())) & (alpha[..., 0] < 0.5)
        if face.any() and solid.any():
            lab = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
            colour = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
            gap &= (grey > np.median(grey[face]) + HAIR_HOLE) & (colour < HAIR_GREY)  # an ear is skin
            if gap.any():
                soft = cv2.GaussianBlur(gap.astype(np.float32), (0, 0), max(1.0, span * 0.03))[..., None]
                out = out * (1 - soft) + np.median(out[solid], axis=0) * soft
    edge = max(1, round(span * HAIR_EDGE))
    keep = cv2.erode(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1,) * 2))
    grown = area | (cv2.dilate(on.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1,) * 2)) > 0)
    return (Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8)),
            head._replace(area=Image.fromarray(grown.astype(np.uint8) * 255)),
            Image.fromarray(keep * 255))


OCCLUSION_SIZE = 256  # the face as XSeg reads it


def occluders(photo: Image.Image, area: Image.Image) -> Image.Image | None:
    """What is in front of the faces changed (`area`, white) in `photo`: a hand, a phone, a
    microphone, a cup (white, soft edged), to be put back over the new face; None when
    nothing is, or without the model. LOCAL_OCCLUSION=0: never."""
    import cv2
    import numpy as np

    import faces

    if os.environ.get("LOCAL_OCCLUSION", "1") == "0":
        return None
    rgb = np.asarray(photo.convert("RGB"))
    h, w = rgb.shape[:2]
    changed = np.asarray(area.convert("L")) > 127
    shape = _shape(OCCLUSION_SIZE, 0.9) > 0  # inside the face itself: brows to chin
    out = np.zeros((h, w), dtype=np.float32)
    for face in faces.find(photo.convert("RGB")):
        x, y = round(face["x"] + face["w"] / 2), round(face["y"] + face["h"] / 2)
        if face.get("kps") is None or not changed[min(y, h - 1), min(x, w - 1)]:
            continue
        model = _occlusion_model()
        if model is None:
            return None
        m = _matrix(face["kps"], OCCLUSION_SIZE)
        crop = cv2.warpAffine(rgb, m, (OCCLUSION_SIZE, OCCLUSION_SIZE), borderMode=cv2.BORDER_REPLICATE)
        blob = (crop[:, :, ::-1].astype(np.float32) / 255)[None]  # BGR, as DeepFaceLab reads
        is_face = model.run(None, {model.get_inputs()[0].name: blob})[0][0, :, :, 0]
        front = (is_face < 0.1) & shape
        # XSeg also leaves out what is not in front of the face but not face either; those are
        # the person's own and are drawn again. Hair over the brow (only below the brows is
        # looked at) and a beard: dark, under the nose, darker than the skin by far.
        k = OCCLUSION_SIZE / SIZE
        front[: round(42 * k)] = False  # the brows (the eyes are at 51.6 in the 128 px face)
        light = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        skin = (is_face >= 0.5) & shape
        if skin.any():
            beard = light < np.median(light[skin]) - 30
            beard[: round(72 * k)] = False  # the nose tip
            front &= ~beard
        # A speck (a nostril, a shadow) is not something in front of the face, nor a band only
        # along its edge (the background beside the cheek): what is held in front of a face
        # (fingers too) reaches into its middle.
        front = cv2.morphologyEx(front.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        count, parts = cv2.connectedComponents(front)
        middle = _shape(OCCLUSION_SIZE, 0.6) > 0
        reaching = np.unique(parts[(front > 0) & middle])
        # Lips (in a beard most of all) read as not face too: a part that is mostly the mouth
        # is the mouth; a hand over the mouth reaches well beyond it.
        corners = cv2.transform(np.asarray(face["kps"], dtype=np.float32)[3:5][None], m)[0]
        mouth = np.zeros_like(front)
        centre = corners.mean(axis=0)
        wide = float(np.linalg.norm(corners[1] - corners[0]))
        cv2.ellipse(mouth, (round(centre[0]), round(centre[1])), (round(wide * 0.8), round(wide * 0.45)), 0, 0, 360, 1, -1)
        reaching = [part for part in reaching if part > 0 and (mouth[parts == part] > 0).mean() < 0.7]
        front = np.where(np.isin(parts, reaching), 255, 0).astype(np.uint8)
        if np.count_nonzero(front) < 0.03 * np.count_nonzero(shape):
            continue
        front = cv2.dilate(front, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        back = cv2.warpAffine(front, cv2.invertAffineTransform(m), (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        out = np.maximum(out, back.astype(np.float32))
    if not out.any():
        return None
    return Image.fromarray(cv2.GaussianBlur(out, (0, 0), 1.5).astype(np.uint8))


def face_points(rgb: Any, face: dict[str, Any]) -> Any | None:
    """68 points of the face in `face`'s box (the photo's pixels), in the usual order: jaw
    0-16, brows 17-26, nose 27-35, eyes 36-47, lips 48-67; None without the model."""
    import cv2
    import numpy as np

    model = _points_model()
    if model is None:
        return None
    x0, y0, x1, y1 = face["x"], face["y"], face["x"] + face["w"], face["y"] + face["h"]
    # The model reads a 256 px picture with the face 195 px wide in its middle.
    k = 195 / max(1, x1 - x0, y1 - y0)
    m = np.array([[k, 0, (256 - (x0 + x1) * k) / 2], [0, k, (256 - (y0 + y1) * k) / 2]], dtype=np.float32)
    crop = cv2.warpAffine(rgb, m, (256, 256), borderValue=0.0)
    found = model.run(None, {model.get_inputs()[0].name: (crop.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)})[0]
    points = found[0, :, :2].astype(np.float32) * (256 / 64)  # given on its 64 px heat maps
    return cv2.transform(points[None], cv2.invertAffineTransform(m))[0]


MOUTH_OPEN = 0.18  # the lips this far apart (of the mouth's width): an open, talking mouth


def mouth_gap(points: Any) -> float:
    """How far the lips are apart (inner lips, points 62 and 66), of the mouth's width."""
    import numpy as np

    p = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(p[66] - p[62]) / (np.linalg.norm(p[54] - p[48]) or 1.0))


def mouth_closed(old_points: Any, new_points: Any) -> bool:
    """The old face's mouth was open (MOUTH_OPEN) and the new face's is less than half as open:
    the swap took away its expression (talking, laughing)."""
    if old_points is None or new_points is None:
        return False
    was = mouth_gap(old_points)
    return was > MOUTH_OPEN and mouth_gap(new_points) < was / 2


def expression(points: Any) -> str:
    """The face's pose and expression in the words an image model knows (", mouth open, ..."),
    from its 68 points: what the head drawn again is told, with the points themselves."""
    import numpy as np

    p = np.asarray(points, dtype=np.float64)
    eyes = float(np.linalg.norm(p[45] - p[36])) or 1.0
    words = []
    if mouth_gap(p) > MOUTH_OPEN:
        words.append("mouth open, talking")
    if abs(p[30][0] - (p[36][0] + p[45][0]) / 2) / eyes > 0.12:
        words.append("face turned to the side")
    if abs(np.degrees(np.arctan2(p[45][1] - p[36][1], p[45][0] - p[36][0]))) > 12:
        words.append("head tilted")
    return "".join(", " + w for w in words)


def pose_image(points: Any, box: tuple[int, int, int, int], size: tuple[int, int]) -> Image.Image:
    """The points as white dots on black, the crop `box` of the photo drawn at `size`: what
    the pose ControlNet reads (as OpenPose draws a face)."""
    import cv2
    import numpy as np

    w, h = size
    out = np.zeros((h, w, 3), dtype=np.uint8)
    sx, sy = w / max(1, box[2] - box[0]), h / max(1, box[3] - box[1])
    r = max(2, round(3 * max(w, h) / 512))
    for x, y in points:
        cv2.circle(out, (round((x - box[0]) * sx), round((y - box[1]) * sy)), r, (255, 255, 255), -1)
    return Image.fromarray(out)


class Head(NamedTuple):
    """A head to draw again (see heads)."""

    who: Any  # the identity it is drawn with (face_id)
    area: Image.Image  # white: the face, the hair, the ears
    below: Image.Image  # the face below the brows, soft edged (see settle_heads)
    points: Any | None  # the 68 points of the face it replaces (face_points), or None
    source: Any = None  # the face's own photo (RGB) and its 68 points, for its skin (_texture)
    guide: Any = None  # the points the head is drawn by: `points` with the person's own jaw line (jaw_guide)


HAIR_ROOM = 0.35  # short hair: how far past the old head's outline (eye distances) the new hair may go
# How far below the old chin (in eye distances) the head is drawn again: above it (negative),
# so the jaw's lower edge is the swapped face's. Down to the chin or below, the model drew the
# photo's white shirt up over the jaw as a turtleneck (3 runs in 4 on a blurry meme).
CHIN_ROOM = -0.3
FADE = 0.15  # how far inside the head (eye distances) the swapped face fades out (see heads)
# The swapped face reaches this far above the eyes (eye distances), fading out over the
# second. From 0.45 the swapper's fringe came in over the brows as a dark slab (a user's meme).
# Lower takes the brows' identity away: on two drawings of that meme, 0.2 read less alike to
# the independent judge (SFace 90 -> 79, 68 -> 65); 0.35 kept the slab out and read as alike
# or more (SFace 90 and 71, ArcFace raw 0.822 -> 0.837, 0.833 -> 0.829).
BELOW_TOP, BELOW_FADE = 0.35, 0.3


def heads(target: Image.Image, source: Image.Image, everyone: bool = False, person: str | None = None,
          source_person: str | None = None, photo: Image.Image | None = None,
          more: list[Image.Image] | None = None, hair_room: float | None = HAIR_ROOM) -> list[Head]:
    """For each face to change in `target` (as swap picks them): the identity of the face taken
    from `source` (face_id), the head round the face (white: the face, the hair and the ears,
    an oval tilted with the face), to be drawn again with that identity, the face below the
    brows (soft edged; see settle_heads), and the points of the face that was there in
    `photo` (the picture before the swap; its pose and expression are kept). hair_room: the
    head reaches no further than this many eye distances past the old head's outline (short
    hair); None: the whole oval (long hair needs the room)."""
    import cv2
    import numpy as np

    import faces

    src_face, targets = _faces(target, source, person, source_person)
    old_person = None
    if hair_room is not None:
        try:
            old_person = np.asarray(faces.person_mask(photo or target)) > 127
        except Exception:  # the person model missing: the whole oval
            old_person = None
    src_rgb = np.asarray(source.convert("RGB"))
    identity_of = who(source, src_face, more)
    src_points = face_points(src_rgb, src_face)
    own = (src_rgb, src_points) if src_points is not None else None
    out = []
    for face in targets if everyone else targets[:1]:
        if face.get("kps") is None:
            continue
        k = np.array(face["kps"], dtype=np.float64)
        eyes, mouth = (k[0] + k[1]) / 2, (k[3] + k[4]) / 2
        span = max(4.0, float(np.linalg.norm(k[1] - k[0])))
        up = eyes - mouth
        up = up / (np.linalg.norm(up) or 1.0)
        # From the chin to above the hair, cheek to ear: the hair is drawn again too.
        centre = eyes * 0.6 + mouth * 0.4 + up * span * 0.5
        angle = float(np.degrees(np.arctan2(k[1][1] - k[0][1], k[1][0] - k[0][0])))
        mask = np.zeros((target.height, target.width), dtype=np.uint8)
        cv2.ellipse(mask, (round(centre[0]), round(centre[1])), (round(span * 1.6), round(span * 2.1)), angle, 0, 360, 255, -1)
        ex, ey = min(max(round(eyes[0]), 0), mask.shape[1] - 1), min(max(round(eyes[1]), 0), mask.shape[0] - 1)
        if old_person is not None and old_person[ey, ex]:  # (not when the person model missed this head)
            # Hair drawn into all of the oval's background comes out big and loose (a curly
            # helmet round a short haired head): kept near the head that was there.
            reach = 2 * max(1, round(span * hair_room)) + 1
            near = cv2.dilate(old_person.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
            mask = mask & (near * 255)
        points = face_points(np.asarray((photo or target).convert("RGB")), face)
        guide = jaw_guide(points, src_points, face.get("kps"), src_face.get("kps"))
        if points is not None:
            # The old face itself, its chin too (lower when the mouth is open), and some room.
            hull = np.zeros_like(mask)
            cv2.fillConvexPoly(hull, cv2.convexHull(np.round(points).astype(np.int32)), 255)
            mask |= cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(span * 0.4) + 1,) * 2))
        yy, xx = np.mgrid[:target.height, :target.width]
        above_eyes = (xx - eyes[0]) * up[0] + (yy - eyes[1]) * up[1]
        if points is not None:
            # Not down to the chin (CHIN_ROOM): there the model draws a white collar round the
            # neck (a turtleneck over the shirt). The swapped jaw, the photo's neck and collar stay.
            chin = float(max(-((p[i] - eyes) @ up) for p in (points, guide if guide is not None else points) for i in range(5, 12)))
            mask[-above_eyes > chin + span * CHIN_ROOM] = 0
        # Faded out inside the head's edge, not cut at it: cut straight at the chin (CHIN_ROOM)
        # the swapped face met the drawn one in a hard line across the jaw (a user's photo).
        fade = max(1, round(span * FADE))
        inner = cv2.erode((mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fade + 1,) * 2))
        below = np.clip((span * BELOW_TOP - above_eyes) / (span * BELOW_FADE), 0, 1) * cv2.GaussianBlur(inner.astype(np.float32), (0, 0), fade / 2)
        out.append(Head(identity_of, Image.fromarray(mask), Image.fromarray((below * 255).astype(np.uint8)), points, own, guide))
    return out


JAW = range(2, 15)  # the jaw line below the ears (the ears' points 0, 1, 15, 16 stay)
JAW_PULL = 0.6  # how far the old jaw line goes to the person's own shape
JAW_MOVE = 0.06  # at most this share of the face's width each point moves
PROFILE = 0.6  # faces turned more than this (eye distances, see turn) are not measured: near profile


def jaw_guide(points: Any, own: Any, kps: Any, own_kps: Any) -> Any | None:
    """The old face's 68 points (`points`) with its jaw line moved part of the way to the
    shape of the person's own (`own`, from their photo): the head drawn by them gets their
    chin and jaw, not the old face's ("this isn't me" comes most from the outline).

    Measured so that a face turned sideways counts too: in eye-to-mouth units along the face
    (a turn narrows a face but leaves its heights: how far the chin and jaw reach below the
    mouth), across from the nose's middle. Of the person's face only the side turned to the
    camera is taken, as its true shape, and mirrored (the far side is squeezed by the turn).
    It goes onto both sides of the old face as that face shows them: its far side squeezed as
    much as it was. Only outward, never into the old face (see below). None without the points
    or for a face nearly in profile (PROFILE). Bounded (JAW_MOVE), so the head still sits on the
    neck."""
    import numpy as np

    if points is None or own is None or kps is None or own_kps is None:
        return None
    if abs(turn(np.asarray(kps))) > PROFILE or abs(turn(np.asarray(own_kps))) > PROFILE:
        return None

    def frame(p: Any) -> tuple[Any, Any, float, Any, float]:
        p = np.asarray(p, np.float64)
        left, right = p[36:42].mean(axis=0), p[42:48].mean(axis=0)
        eyes = (left + right) / 2
        x = (right - left) / max(float(np.linalg.norm(right - left)), 1e-6)
        axes = np.stack([x, np.array([-x[1], x[0]])])  # across, and down the face
        unit = max(float((p[48:68].mean(axis=0) - eyes) @ axes[1]), 1e-6)  # eyes to mouth
        local = (p - eyes) @ axes.T / unit
        return eyes, axes, unit, local, float(local[27:31, 0].mean())  # the nose's middle

    eyes, axes, unit, here, mid = frame(points)
    _, _, _, theirs, their_mid = frame(own)
    pairs = [(i, 16 - i) for i in range(2, 8)]  # left and right of the chin (point 8)
    half = lambda loc, m, i, j: (m - loc[i, 0], loc[j, 0] - m)  # how far out each side reaches

    def wider(loc: Any, m: float) -> int:  # 0: the left side, 1: the right (the one facing the camera)
        sides = np.array([half(loc, m, i, j) for i, j in pairs]).sum(axis=0)
        return int(sides[1] > sides[0])

    near = wider(theirs, their_mid)
    shown = wider(here, mid)
    want = here.copy()
    for i, j in pairs:
        reach = half(theirs, their_mid, i, j)[near]
        depth = theirs[(i, j)[near], 1]
        old = half(here, mid, i, j)
        squeeze = old[1 - shown] / max(old[shown], 1e-6)  # how much narrower this face shows its far side
        for side, k in ((0, i), (1, j)):
            out_reach = reach * (1.0 if side == shown else squeeze)
            want[k] = [mid - out_reach if side == 0 else mid + out_reach, depth]
    want[8] = [here[8, 0], theirs[8, 1]]  # the chin: as low as theirs, where this one is across
    width = float(np.linalg.norm(np.asarray(points[16], np.float64) - points[0])) or 1.0
    out = np.asarray(points, np.float64).copy()
    middle = out[27:36].mean(axis=0)  # the nose
    for k in JAW:
        move = JAW_PULL * (want[k] - here[k]) @ axes * unit  # in pixels
        # Only outward (a wider, longer jaw): a jaw drawn inside the old one leaves a strip
        # between them, and the model fills it with a collar curling round the jaw.
        out_dir = (out[k] - middle) / max(float(np.linalg.norm(out[k] - middle)), 1e-6)
        move = max(0.0, float(move @ out_dir)) * out_dir
        move *= min(1.0, JAW_MOVE * width / max(float(np.linalg.norm(move)), 1e-9))
        out[k] = out[k] + move
    return out


def face_only(head: Head) -> Head:
    """`head` drawn again only in the face (brows, eyes, nose, mouth, chin, cheeks, a little
    wider), not the hair: for a new expression of the same person. Without the face's points
    the whole head."""
    import cv2
    import numpy as np

    if head.points is None:
        return head
    points = np.asarray(head.points, dtype=np.float32)
    span = float(np.ptp(points[:17, 0])) or 1.0  # the jaw from ear to ear
    mask = np.zeros((head.area.height, head.area.width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(points).astype(np.int32)), 255)
    grow = 2 * max(1, round(span * 0.12)) + 1
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    mask = np.minimum(mask, np.asarray(head.area.convert("L")))
    return head._replace(area=Image.fromarray(mask))


# The face's outline and nose (jaw 0-16, nose 27-35) of its 68 points: they hold the head's
# pose and shape while the brows, eyes and mouth (the expression) are drawn anew.
OUTLINE = list(range(17)) + list(range(27, 36))


def judge_who(source: Image.Image, face: dict[str, Any], more: list[Image.Image] | None = None) -> Any | None:
    """who, as the second judge reads the person; None without that model."""
    if _extra_model("judge") is None:
        return None
    return who(source, face, more, judge_id)


class Verdict(NamedTuple):
    """Both judges on one new face, on the common scale (scaled): ArcFace and SFace 0-100
    (sface None without that model), the face's detail, and whether to trust it."""
    arcface: float
    sface: float | None
    detail: float
    low_detail: bool  # too blurry for any judge to be sure (LOW_DETAIL)
    doubt: bool  # the judges disagree by more than DOUBT


def verdict(picture: Image.Image, source: Image.Image, found: list[Head], more: list[Image.Image] | None = None,
            source_person: str | None = None) -> Verdict | None:
    """The least alike of the new faces (found: their heads) to the person of `source` (and
    `more`), by both judges; None when no new face is found."""
    import numpy as np

    import faces

    rgb = np.asarray(picture.convert("RGB"))
    seen = [f for f in faces.find(source.convert("RGB")) if f.get("kps") is not None]
    if not seen:
        return None
    face = pick(seen, source_person, "yüzü alınacak fotoğrafta") if source_person else max(seen, key=lambda f: f["w"] * f["h"])
    person = judge_who(source, face, more)
    worst: Verdict | None = None
    drawn = [f for f in faces.find(picture.convert("RGB")) if f.get("kps") is not None]
    for one in found:
        inside = np.asarray(one.area.convert("L")) > 127
        here = [f for f in drawn if inside[min(round(f["y"] + f["h"] / 2), inside.shape[0] - 1),
                                           min(round(f["x"] + f["w"] / 2), inside.shape[1] - 1)]]
        if not here:
            continue
        f = max(here, key=lambda f: f["w"] * f["h"])
        detail = face_detail(rgb, f["kps"])
        arc = scaled(float(face_id(rgb, f["kps"]) @ one.who), "arcface", detail)
        theirs = judge_id(rgb, f["kps"]) if person is not None else None
        sf = None if theirs is None else scaled(float(theirs @ person), "sface", detail)
        v = Verdict(round(arc, 1), None if sf is None else round(sf, 1), round(detail, 2), detail < LOW_DETAIL,
                    sf is not None and abs(arc - sf) > DOUBT)
        if worst is None or min(v.arcface, v.sface if v.sface is not None else 100) < min(worst.arcface, worst.sface if worst.sface is not None else 100):
            worst = v
    return worst


def likeness(picture: Image.Image, who: Any, area: Image.Image, read: Callable[[Any, Any], Any] | None = None) -> float:
    """How alike (ArcFace, -1..1) to `who` the face in `picture` whose middle is inside `area`
    is; -1 when there is none."""
    import numpy as np

    import faces

    inside = np.asarray(area.convert("L")) > 127
    best = -1.0
    rgb = None
    for face in faces.find(picture.convert("RGB")):
        x, y = round(face["x"] + face["w"] / 2), round(face["y"] + face["h"] / 2)
        if face.get("kps") is None or not inside[min(y, inside.shape[0] - 1), min(x, inside.shape[1] - 1)]:
            continue
        rgb = np.asarray(picture.convert("RGB")) if rgb is None else rgb
        seen = (read or face_id)(rgb, face["kps"])
        if seen is not None:
            best = max(best, float(seen @ who))
    return best


# How far the new face's skin goes to the old one's colour in this light. At 0.8 the face
# stayed paler and less warm than the meme round it (takım: a* -3.2 against the old face's
# skin), pasted on; at 1.0 -1.7, as alike to the person (ArcFace 0.76).
TONE = 1.0


def _new_points(out: Any, head: Head) -> Any | None:
    """The 68 points of the new face inside `head` in `out`, or None."""
    import numpy as np

    import faces

    inside = np.asarray(head.area)
    found = [f for f in faces.find(Image.fromarray(out)) if f.get("kps") is not None
             and inside[min(out.shape[0] - 1, round(f["y"] + f["h"] / 2)), min(out.shape[1] - 1, round(f["x"] + f["w"] / 2))] > 127]
    return face_points(out, found[0]) if found else None


def _tone(out: Any, photo: Any, head: Head, points: Any) -> Any:
    """The new face (in `out`) in the light of the old one (in `photo`): the old face's skin
    colour as this photo's light makes it (warm, cold) mostly taken (TONE), its brightness
    half way (the new person's skin may be lighter or darker), and its light and shadow (which
    side is lit) half way. A drawn face otherwise looks pale and evenly lit, pasted."""
    import cv2
    import numpy as np

    if head.points is None or points is None:
        return out

    def skin_of(rgb: Any, pts: Any) -> Any:  # the face inside its outline, where it is skin
        hull = np.zeros(rgb.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.round(pts[:27]).astype(np.int32)), 255)
        inner = cv2.erode(hull, np.ones((9, 9), np.uint8)) > 0
        return inner & (cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb), (30, 133, 70), (255, 185, 140)) > 0)

    old, new = skin_of(photo, head.points), skin_of(out, points)
    if old.sum() < 200 or new.sum() < 200:
        return out
    lab_new = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_old = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    want = lab_old[old].mean(axis=0)
    body = _body_skin(photo, head, int(old.sum()))
    if body is not None:  # the face as light as the person's hands and neck, half way
        want[0] += BODY_LIGHT * (body - want[0])
    shift = np.clip((want - lab_new[new].mean(axis=0)) * TONE, [-30, -15, -15], [30, 15, 15])
    # Without the body only half way: the new person's skin may be lighter or darker. With
    # it, all the way to the middle of face and body (the photo's light on this skin).
    shift[0] *= 0.5 if body is None else 1.0
    area = cv2.GaussianBlur((np.asarray(head.area) > 127).astype(np.float32), (0, 0), 4)
    # The new face itself too, its chin with it: the head's area stops above the old chin
    # (CHIN_ROOM), and a chin left out kept its old colour as a pale band under the toned
    # cheeks (a meme with a big, brightly lit lower face: in all three settings).
    own = np.zeros(out.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(own, cv2.convexHull(np.round(points[:27]).astype(np.int32)), 1)
    area = np.maximum(area, cv2.GaussianBlur(own.astype(np.float32), (0, 0), 4))
    span = float(np.linalg.norm(points[45] - points[36])) or 10.0
    # The light the model drew on the cheek too: too white for the skin test, it was left out
    # and stayed pale in the toned (darker, warmer) face, a patch under the eye. Lighter than
    # the skin and on it (not the eyes, brows, nose or mouth): hair is darker, not taken.
    shine = _skin_only(out.shape[:2], points, max(2, round(span * 0.1))) & ~new
    shine &= lab_new[..., 0] > np.median(lab_new[new][:, 0])
    weight = cv2.GaussianBlur((new | shine).astype(np.float32), (0, 0), 3) * area
    # The colour (a, b) moved as much as the pixel is light: a light's colour on a shadow is
    # weak. The same shift on the dark round the eyes made it a red-brown rim (takım and ceket).
    light = np.clip(lab_new[..., 0] / max(1.0, float(np.median(lab_new[new][:, 0]))), 0, 1)
    moved = shift * weight[..., None]
    moved[..., 1:] *= light[..., None]
    toned = cv2.cvtColor(np.clip(lab_new + moved, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    lit = _relight(toned, photo, old.astype(np.uint8) * 255, span * 2)
    done = (toned.astype(np.float32) + lit.astype(np.float32)) / 2
    keep = (area <= 1e-3)[..., None]  # outside the head not a pixel changes
    return np.where(keep, out.astype(np.float32), done)


BODY_LIGHT = 0.8  # how far the face's brightness goes to that of the person's other skin (_body_skin)


def _body_skin(photo: Any, head: Head, face_px: int) -> float | None:
    """The brightness (Lab L) of the person's skin outside the head (hands, arms, neck), or
    None when too little shows. A face drawn again keeps the old face's light, but a face
    much lighter than the hands of its own body looks put on (a bright, washed-out meme face
    above darker hands). Skin is told from a warm grey suit by its colour (Lab a and b)."""
    import cv2
    import numpy as np

    import faces

    try:
        person = np.asarray(faces.person_mask(Image.fromarray(photo))) > 127
    except Exception:  # the person model missing: the old face alone
        return None
    lab = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB)
    skin = ((cv2.inRange(cv2.cvtColor(photo, cv2.COLOR_RGB2YCrCb), (30, 138, 77), (235, 180, 127)) > 0)
            & (lab[..., 1] > 137) & (lab[..., 2] > 133))
    skin = cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    near = max(5, round(np.sqrt(face_px) * 0.2))
    head_area = cv2.dilate((np.asarray(head.area) > 127).astype(np.uint8), np.ones((near, near), np.uint8)) > 0
    body = person & skin & ~head_area
    if body.sum() < max(400, face_px // 4):
        return None
    return float(lab[..., 0][body].mean())


# How much of the person's own skin marks (_own_skin) goes onto the new face. ArcFace likeness
# did not change with it (0.84 on a sharp photo, 0.88 on a blurry meme, each +-0.005 from 0.4
# to 0.8): it is for the eye (the shadows under their eyes, their moles), not the score.
OWN_SKIN = 0.6
OWN_BAND = (0.03, 0.12)  # the size of those marks, in eye distances: moles, freckles, shadows under the eyes
# Marks are taken this far (in eye distances) inside the outline of the face in the person's
# photo, and off its eyes, brows, nose and mouth: there the band is the face's edge against
# the background or the side of the nose, not a mark. From a face turned three quarters that
# edge, stretched onto a face looking ahead, drew a light line down the cheek (ceket x IMG_2917).
OWN_INSIDE = 0.35
# And this far (in eye distances) from the nose: beside it a turned face has its cheek's light
# and the nose's shadow side by side, which shrunk onto a smaller face is a sharp light and
# dark line, not a mark.
OWN_NOSE = 0.3


def _warp_face(src: Any, src_points: Any, points: Any, shape: tuple[int, int]) -> tuple[Any, Any]:
    """`src` (H x W, float) moved onto the face whose 68 points are `points`, triangle by
    triangle (each triangle of src_points onto the same triangle of points), and how much each
    pixel is to be trusted: 0 where the source face is turned away (a triangle squeezed to less
    than half its usual size there: the far side of a face looking sideways)."""
    import cv2
    import numpy as np

    h, w = shape
    out = np.zeros((h, w), np.float32)
    trust = np.zeros((h, w), np.float32)
    rect = (0, 0, w, h)
    subdiv = cv2.Subdiv2D(rect)
    inside = [(i, (float(x), float(y))) for i, (x, y) in enumerate(points) if 0 <= x < w and 0 <= y < h]
    index = {}
    for i, xy in inside:
        subdiv.insert(xy)
        index[(round(xy[0], 2), round(xy[1], 2))] = i
    triangles = []
    for t in subdiv.getTriangleList():
        ids = [index.get((round(float(t[k]), 2), round(float(t[k + 1]), 2))) for k in (0, 2, 4)]
        if None not in ids:
            triangles.append(ids)
    if not triangles:
        return out, trust
    span_src = float(np.linalg.norm(src_points[45] - src_points[36])) or 1.0
    span_dst = float(np.linalg.norm(points[45] - points[36])) or 1.0
    def area(tri: Any) -> float:
        (ax, ay), (bx, by) = tri[1] - tri[0], tri[2] - tri[0]
        return abs(float(ax * by - ay * bx)) / 2

    ratios = [area(src_points[t] / span_src) / max(area(points[t] / span_dst), 1e-9) for t in triangles]
    usual = float(np.median(ratios)) or 1.0
    for t, ratio in zip(triangles, ratios):
        a, b = np.float32(src_points[t]), np.float32(points[t])
        x, y, bw, bh = cv2.boundingRect(b)
        if bw < 2 or bh < 2:
            continue
        move = cv2.getAffineTransform(a, b - np.float32([x, y]))
        part = cv2.warpAffine(src, move, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = np.zeros((bh, bw), np.uint8)
        cv2.fillConvexPoly(mask, np.round(b - [x, y]).astype(np.int32), 1)
        y1, x1 = min(h, y + bh), min(w, x + bw)
        m = mask[: y1 - y, : x1 - x] > 0
        out[y:y1, x:x1][m] = part[: y1 - y, : x1 - x][m]
        trust[y:y1, x:x1][m] = 1.0 if ratio / usual >= 0.5 else 0.0
    return out, trust


def _own_skin(out: Any, head: Head, points: Any) -> Any:
    """The new face (in `out`) with the person's own skin marks from their photo: moles,
    freckles, the shadows under their eyes, a redder cheek (OWN_BAND: bigger than pores,
    smaller than the light on the face), each moved onto the same place of the new face by the
    68 points (_warp_face), on the skin only (not the eyes, brows, mouth), OWN_SKIN of them.
    Relative to brightness, so a selfie in the dark gives as much as one in daylight. The
    model draws a stranger's even skin; the tiled pores (_texture) are anyone's."""
    import cv2
    import numpy as np

    if head.source is None or points is None:
        return out
    rgb, own = head.source
    own_span = float(np.linalg.norm(own[45] - own[36]))
    new_span = float(np.linalg.norm(points[45] - points[36]))
    if own_span < 12 or new_span < 8:
        return out
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    small, large = (own_span * k for k in OWN_BAND)
    marks = []
    for c in range(3):
        band = cv2.GaussianBlur(lab[..., c], (0, 0), small) - cv2.GaussianBlur(lab[..., c], (0, 0), large)
        if c == 0:
            band = band / max(20.0, float(np.median(lab[..., 0])))  # relative to the photo's light
        marks.append(band)
    h, w = out.shape[:2]
    moved = []
    trust = None
    for band in marks:
        m, t = _warp_face(band, own, points, (h, w))
        # Smoothed again at the new face's size: shrunk onto a smaller face, a mark's soft edge
        # comes out sharper than any mark there can be.
        moved.append(cv2.GaussianBlur(m, (0, 0), max(0.5, new_span * OWN_BAND[0])))
        trust = t
    inner = _skin_only(rgb.shape[:2], own, max(2, round(own_span * 0.1))).astype(np.uint8)
    edge = max(1, round(own_span * OWN_INSIDE))
    outline = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(outline, cv2.convexHull(np.round(own[:27]).astype(np.int32)), 1)
    inner &= cv2.erode(outline, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1,) * 2))
    nose = np.zeros_like(outline)
    cv2.fillConvexPoly(nose, cv2.convexHull(np.round(own[27:36]).astype(np.int32)), 1)
    away = max(1, round(own_span * OWN_NOSE))
    inner &= 1 - cv2.dilate(nose, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * away + 1,) * 2))
    inner = cv2.GaussianBlur(inner.astype(np.float32), (0, 0), max(1.0, own_span * 0.05))
    inside, _ = _warp_face(inner, own, points, (h, w))
    grow = max(2, round(new_span * 0.1))
    skin = _skin_only((h, w), points, grow).astype(np.float32) * trust * np.clip(inside, 0, 1)
    weight = cv2.GaussianBlur(skin, (0, 0), max(1.0, new_span * 0.08)) * OWN_SKIN
    target = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float32)
    target[..., 0] += np.clip(moved[0] * target[..., 0], -25, 25) * weight
    for c in (1, 2):
        target[..., c] += np.clip(moved[c], -8, 8) * weight * 0.5
    done = cv2.cvtColor(np.clip(target, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return np.where((weight < 0.02)[..., None], out, done)


def _skin_only(shape: tuple[int, int], points: Any, grow: int) -> Any:
    """White on the face's skin: inside its outline, without the brows, eyes, nose and mouth
    (each grown by `grow` pixels)."""
    import cv2
    import numpy as np

    skin = np.zeros(shape, dtype=np.uint8)
    cv2.fillConvexPoly(skin, cv2.convexHull(np.round(points[:27]).astype(np.int32)), 255)
    for part in (range(17, 22), range(22, 27), range(27, 36), range(36, 42), range(42, 48), range(48, 60)):
        polygon = np.round(points[list(part)]).astype(np.int32)
        cv2.fillConvexPoly(skin, cv2.convexHull(polygon), 0)
        cv2.polylines(skin, [polygon], True, 0, thickness=2 * grow)
    return skin > 0


def _texture(out: Any, head: Head, points: Any) -> Any:
    """The new face (in `out`) with the fine texture of the person's own skin (pores, small
    spots, unevenness): a patch of the bigger cheek in their photo, at the new face's size,
    only its finest detail, laid over the new face's skin (not the eyes, brows, nose, mouth)
    in mirrored tiles. Relative to brightness, so a selfie taken in the dark gives as much
    texture as one in daylight. A drawn face is otherwise smooth as plastic. On a blurry meme
    this lifted ArcFace likeness a little (0.665 -> 0.676)."""
    import cv2
    import numpy as np

    if head.source is None or points is None:
        return out
    rgb, own = head.source
    own_span = float(np.linalg.norm(own[45] - own[36]))
    new_span = float(np.linalg.norm(points[45] - points[36]))
    if own_span < 8 or new_span < 8:
        return out
    # The bigger cheek (the one turned to the camera): half way from the jaw to the nose.
    (cx, cy), half = max((((own[jaw] + own[nose]) / 2, int(np.linalg.norm(own[jaw] - own[nose]) * 0.3))
                         for jaw, nose in ((3, 31), (13, 35))), key=lambda cheek: cheek[1])
    y0, x0 = int(cy) - half, int(cx) - half
    if half < 6 or y0 < 0 or x0 < 0 or y0 + 2 * half > rgb.shape[0] or x0 + 2 * half > rgb.shape[1]:
        return out
    # The middle half of it: a shadow or the edge of the jaw at a corner, tiled, came out as a
    # row of dots across both cheeks (a user's photo).
    q = half // 2
    patch = np.ascontiguousarray(rgb[y0 + q:y0 + 2 * half - q, x0 + q:x0 + 2 * half - q])
    skin = cv2.inRange(cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb), (30, 133, 70), (255, 185, 140)) > 0
    if skin.mean() < 0.6:  # hair, a hand or a shadow over the cheek: no clean skin to take
        return out
    k = new_span / own_span
    small = cv2.resize(patch, None, fx=min(1.0, k), fy=min(1.0, k), interpolation=cv2.INTER_AREA)
    light = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    fine = light - cv2.GaussianBlur(light, (0, 0), 1.5)
    # No one spot repeated: what stands out from the pores (an edge, a mark) is left out.
    fine = np.where(np.abs(fine) > 2 * fine.std(), 0.0, fine) / max(20.0, float(light.mean()))
    tile = np.block([[fine, fine[:, ::-1]], [fine[::-1], fine[::-1, ::-1]]])
    h, w = out.shape[:2]
    field = np.tile(tile, (h // tile.shape[0] + 1, w // tile.shape[1] + 1))[:h, :w]
    grow = max(2, round(new_span * 0.15))
    # Soft edged, but faded out within the margin kept round the eyes, brows, nose and mouth.
    weight = cv2.GaussianBlur(_skin_only((h, w), points, grow).astype(np.float32), (0, 0), grow / 3)
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] += np.clip(field * lab[..., 0], -12, 12) * weight
    done = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return np.where((weight < 0.05)[..., None], out, done)  # the rest exactly as it was


# A head drawn again may be this much sharper than the photo it goes into (Laplacian
# variance): the eyes still read, but it no longer looks cut out. Half way from drawn to the
# photo's sharpness left a head 4.5 times as sharp as a blurry meme around it. At 1.6 a head
# still read as pasted on (ceket: 1.38 times the old face's sharpness, takım 2.2); at 1.2
# 0.89 and 1.9, as alike to the person (settle_keeping softens less where it is not).
SHARP_OVER = 1.2


def _feature_weight(shape: tuple[int, int], points: Any, features: Any = None) -> Any:
    """How much of the softening each place of the face takes (SOFTEN_FEATURES): less on the
    eyes and brows and on the nose and mouth, which carry who the person is, all of it on the
    skin and the edge. Soft edged; 1 everywhere without the face's points."""
    import cv2
    import numpy as np

    weight = np.ones(shape, dtype=np.float32)
    if points is None:
        return weight
    span = float(np.linalg.norm(points[45] - points[36])) or 10.0
    grow = 2 * max(1, round(span * 0.12)) + 1
    for parts, amount in features or SOFTEN_FEATURES:
        place = np.zeros(shape, dtype=np.uint8)
        for part in parts:
            cv2.fillConvexPoly(place, cv2.convexHull(np.round(points[list(part)]).astype(np.int32)), 255)
        place = cv2.dilate(place, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))) > 0
        weight = np.where(place, np.minimum(weight, amount), weight)
    return cv2.GaussianBlur(weight, (0, 0), span * 0.15)


# Bölgesel bozma: the share of the softening the eyes and brows, and the nose and mouth take
# (the rest of the face all of it). A blurry meme's own eyes are blurry too, but a new face
# softened evenly loses its identity first there (ArcFace reads the eyes, brows and mouth).
# On the blurry meme (2.7 -> 1.8 times as sharp as the photo) 0.7 and 0.85 kept ArcFace and
# SFace at 100 on the common scale (raw ArcFace 0.79 -> 0.77); 0.5 and 0.7 left the eyes and
# mouth crisp in a soft face, pasted on.
SOFTEN_FEATURES = (((range(17, 22), range(22, 27), range(36, 42), range(42, 48)), 0.7),
                   ((range(27, 36), range(48, 68)), 0.85))


EDGE_IN = 2  # pixels inside the head's edge where the photo starts coming back (settle_heads)


def settle_heads(drawn: Image.Image, swapped: Image.Image, changed: Image.Image, photo: Image.Image,
                 found: list[Head], over: float | None = None, features: Any = None) -> Image.Image:
    """The heads drawn again (`drawn`, see heads) and then swapped once more (`swapped`, changed
    where `changed` is white) put together: the swapped face only below the brows (above
    them the swapper draws the new fringe again, as a dark band), the heads blurred to a
    little sharper than the photo (SHARP_OVER; fully as blurry as a blurry meme they look
    smeared, as sharp as drawn they look cut out; the eyes, brows, nose and mouth less,
    SOFTEN_FEATURES), and round the new head the photo's own background (the model draws it
    again too, smoother: an oval shows). over: how much sharper than the photo the heads may
    stay (SHARP_OVER when None; see settle_keeping)."""
    import cv2
    import numpy as np

    import faces

    below = np.zeros((drawn.height, drawn.width), dtype=np.float32)
    head = np.zeros_like(below)
    for one in found:
        below = np.maximum(below, np.asarray(one.below.convert("L"), dtype=np.float32) / 255)
        head = np.maximum(head, np.asarray(one.area.convert("L"), dtype=np.float32))
    keep = (np.asarray(changed.convert("L"), dtype=np.float32) / 255 * below)[..., None]
    lower = _chin_as_swapped(np.asarray(drawn.convert("RGB")), np.asarray(swapped.convert("RGB")), keep[..., 0], below, head)
    out = lower.astype(np.float32) * (1 - keep) + np.asarray(swapped.convert("RGB"), dtype=np.float32) * keep
    out = np.clip(out, 0, 255).astype(np.uint8)
    for one in found:  # the person's own skin marks, before the softening: as blurry as the rest then
        out = _own_skin(out, one, _new_points(out, one))
    soft = _match_sharpness(out, np.asarray(photo.convert("RGB")), head.astype(np.uint8), over or SHARP_OVER,
                            SHRINK_STEPS_DEEP)
    blend = cv2.GaussianBlur(head / 255, (0, 0), 6)
    for one in found:
        blend = blend * _feature_weight(blend.shape, _new_points(out, one), features)
    blend = blend[..., None]
    out = out.astype(np.float32) * (1 - blend) + soft.astype(np.float32) * blend
    for one in found:
        rgb = np.clip(out, 0, 255).astype(np.uint8)
        points = _new_points(rgb, one)
        rgb = np.clip(_tone(rgb, np.asarray(photo.convert("RGB")), one, points), 0, 255).astype(np.uint8)
        out = _texture(rgb, one, points).astype(np.float32)
    # The person as drawn (the new hair too), a little wider; outside it inside the oval, the
    # photo, where it is background (not the old head: its ear or hair would come back).
    span = max(4, round(np.sqrt(np.count_nonzero(head)) / 12))
    person = np.asarray(faces.person_mask(drawn, grow=span), dtype=np.float32) / 255
    old = np.asarray(faces.person_mask(photo, grow=span // 2), dtype=np.float32) / 255
    background = cv2.GaussianBlur((head / 255) * (1 - person) * (1 - old), (0, 0), span / 2)[..., None]
    out = out * (1 - background) + np.asarray(photo.convert("RGB"), dtype=np.float32) * background
    # Outside the head's area the photo as it was: the model draws a dotted line just outside
    # the edge of what it draws (and a light halo past it), which the soft paste took in.
    inside = (head > 127).astype(np.uint8)
    beyond = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 3) - cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    back = np.clip((beyond + EDGE_IN) / (EDGE_IN + 1), 0, 1)
    for one in found:  # not the old face itself: below the head's edge there the swapped face belongs
        if one.points is not None:
            pts = np.asarray(one.points, np.float64)
            face = np.zeros_like(inside)
            cv2.fillConvexPoly(face, cv2.convexHull(np.round(pts).astype(np.int32)), 1)
            grow = max(3, round(float(np.linalg.norm(pts[45] - pts[36])) * 0.3))
            face = cv2.dilate(face, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
            back = back * (1 - cv2.GaussianBlur(face.astype(np.float32), (0, 0), grow / 2))
    back = back[..., None]
    out = out * (1 - back) + np.asarray(photo.convert("RGB"), dtype=np.float32) * back
    return Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8))


def _chin_as_swapped(drawn: Any, swapped: Any, keep: Any, below: Any, head: Any) -> Any:
    """drawn (RGB) with the bottom of its face as light as the swapped face just above it.
    Below the swapped part (`keep`, which ends under the mouth) the face is the model's drawing,
    and the model draws a face paler than the swapper: on a bearded meme (ceket) the chin
    came out 20-25 lighter (Lab L) than the face above it, a bright band. The difference is
    measured in the lower half of the swapped part and taken off the drawing below it, down
    to a little past the head's area; the forehead and hair (above) are left as drawn."""
    import cv2
    import numpy as np

    rows = np.nonzero(below.max(axis=1) > 0.5)[0]
    if len(rows) < 4:
        return drawn
    middle = int(rows.mean())
    lab_d = cv2.cvtColor(drawn, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_s = cv2.cvtColor(swapped, cv2.COLOR_RGB2LAB).astype(np.float32)
    lower = np.zeros(keep.shape, dtype=bool)
    lower[middle:] = True
    measured = lower & (keep > 0.9)
    if measured.sum() < 50:
        return drawn
    shift = float(np.clip(np.median(lab_s[..., 0][measured] - lab_d[..., 0][measured]), -CHIN_MATCH, CHIN_MATCH))
    if abs(shift) < 2:
        return drawn
    # The head's area, carried a third of the face's height further down: the new face's chin
    # goes on below it (the area stops above the old chin), drawn there too.
    reach = max(3, len(rows) // 3)
    inside = (head > 127).astype(np.uint8)
    down = cv2.dilate(inside, np.ones((reach + 1, 1), np.uint8), anchor=(0, reach))  # each row takes the rows above it
    zone = (inside | down) > 0
    chin = (lower & zone).astype(np.float32) * (1 - keep)
    span = max(2.0, len(rows) / 8)
    chin = cv2.GaussianBlur(chin, (0, 0), span) * zone
    lab_d[..., 0] = np.clip(lab_d[..., 0] + shift * chin, 0, 255)
    moved = cv2.cvtColor(lab_d.round().astype(np.uint8), cv2.COLOR_LAB2RGB)
    return np.where((chin > 1e-3)[..., None], moved, drawn)  # elsewhere not a pixel changes


CHIN_MATCH = 30.0  # at most this much lighter or darker (Lab L)


# The settled head at least this alike to the person (ArcFace) as before it was softened.
# ArcFace reads any blurry face as less alike, so not much more: on a blurry meme even
# softening kept 0.86 of it (0.89 -> 0.77), regional 0.90 (-> 0.80), and with 0.9 asked the
# head stayed sharp, pasted on again.
KEEP_IDENTITY = 0.85
SOFTER = (2.5, 4.0)  # then softened less: allowed this many times as sharp as the photo
# Before that, the eyes, brows, nose and mouth softened less (as SOFTEN_FEATURES was): on the
# blurry meme 2.2 times as sharp as the photo, ArcFace 0.90 of before; else a face that lost a
# little too much went straight to 4.5 times as sharp, pasted on.
GENTLER_FEATURES = ((SOFTEN_FEATURES[0][0], 0.5), (SOFTEN_FEATURES[1][0], 0.7))


def settle_keeping(drawn: Image.Image, swapped: Image.Image, changed: Image.Image, photo: Image.Image,
                   found: list[Head]) -> tuple[Image.Image, float, float]:
    """settle_heads, softened less (SOFTER) when the softening took away too much of who the
    person is: the result, and how alike to the person (ArcFace) the face was before it was
    settled and is after. Softened to the photo the face fits the meme; but not at the cost of
    looking like someone else (kimlik_temiz, kimlik_son)."""
    clean = min((likeness(swapped, one.who, one.area) for one in found), default=-1.0)
    out, kept = swapped, clean
    for over, features in ((None, None), (None, GENTLER_FEATURES), *((o, GENTLER_FEATURES) for o in SOFTER)):
        out = settle_heads(drawn, swapped, changed, photo, found, over, features)
        kept = min((likeness(out, one.who, one.area) for one in found), default=-1.0)
        if clean <= 0 or kept >= KEEP_IDENTITY * clean:
            break
    return out, clean, kept


def _match_colour(face: Any, photo: Any, face_mask: Any, photo_mask: Any, amount: float = 0.8) -> Any:
    """face (RGB) with the colour and brightness of the skin in photo (Lab mean and spread,
    inside each mask), most of the way: the face takes the light of the photo it goes into."""
    import cv2
    import numpy as np

    a = cv2.cvtColor(face, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    fa, fb = a[face_mask > 127], b[photo_mask > 127]
    if len(fa) < 16 or len(fb) < 16:
        return face
    scale = np.clip(fb.std(0) / np.maximum(fa.std(0), 1.0), 0.6, 1.6)
    moved = (a - fa.mean(0)) * scale + fb.mean(0)
    out = a + amount * (moved - a)
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def turn(kps: Any) -> float:
    """How far the face is turned: the nose tip's distance from the middle of the eyes, in
    eye distances; negative is to the picture's left."""
    (lx, _), (rx, _), (nx, _) = kps[0], kps[1], kps[2]
    return (nx - (lx + rx) / 2) / max(1.0, abs(rx - lx))


def _mirror(kps: Any, width: int) -> list[list[float]]:
    """The five points of the mirrored picture, in the order the template wants (the picture's
    left eye first, ...)."""
    m = [[width - 1 - x, y] for x, y in kps]
    return [m[1], m[0], m[2], m[4], m[3]]


def _skin_outline(face: Any, oval: Any) -> Any:
    """The part of `oval` that is the face itself: the outline around its skin (eyes, brows and
    mouth inside), so hair or background beside a turned face is not taken along. The oval
    when too little looks like skin (unusual light or skin colour)."""
    import cv2
    import numpy as np

    ycrcb = cv2.cvtColor(face, cv2.COLOR_RGB2YCrCb)
    # Skin colour, and not much darker than the face's middle (brown hair has a skin colour).
    middle = cv2.erode(oval, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=3)
    bright = float(np.median(ycrcb[..., 0][middle > 0])) if middle.any() else 0.0
    skin = cv2.inRange(ycrcb, (max(30, round(bright * 0.6)), 133, 70), (255, 185, 140)) & oval
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(skin)
    if count < 2:
        return oval
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[biggest, cv2.CC_STAT_AREA] < 0.4 * np.count_nonzero(oval):
        return oval
    # The eyes, brows and mouth are holes in the skin: filled. Hair over the forehead is not
    # surrounded by skin, so the outline stops at the hairline.
    face = (labels == biggest).astype(np.uint8) * 255
    k = max(3, int(np.sqrt(np.count_nonzero(oval)) / 8) | 1)
    face = cv2.morphologyEx(face, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    outside = np.pad(face, 1)
    flood = np.zeros((outside.shape[0] + 2, outside.shape[1] + 2), np.uint8)
    cv2.floodFill(outside, flood, (0, 0), 255)
    holes = cv2.bitwise_not(outside[1:-1, 1:-1])
    return (face | holes) & oval


# How small _match_sharpness makes a face, at most. A head drawn again (settle_heads) is
# about 16 times as sharp as a blurry 640 px meme (Laplacian variance): stopping at 0.21 it
# stayed twice as sharp whatever SHARP_OVER asked; down to 0.1 (DEEP) it reaches it.
SHRINK_STEPS = (1.0, 0.8, 0.64, 0.51, 0.41, 0.33, 0.26, 0.21)
SHRINK_STEPS_DEEP = SHRINK_STEPS + (0.17, 0.13, 0.1)


def _match_sharpness(face: Any, photo: Any, mask: Any, over: float = 1.15, steps: Any = None) -> Any:
    """face softened until it is no more than `over` times as sharp as the photo inside mask: a
    sharp face on a blurry photo (a meme, a screenshot) looks cut out."""
    import cv2
    import numpy as np

    inside = mask > 127
    if np.count_nonzero(inside) < 64:
        return face

    def detail(img: Any) -> float:
        # Edges a pixel or more wide, not grain or JPEG noise: a blurry, noisy meme has
        # little of the first and much of the second (its grain is put back later).
        grey = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (0, 0), 1.0)
        return float(cv2.Laplacian(grey, cv2.CV_32F)[inside].var())

    # Made smaller and enlarged again, as a low resolution photo is: the eyes, brows and mouth
    # stay readable shapes, where a Gaussian blur of the same softness smears them away.
    want = detail(photo)
    h, w = face.shape[:2]
    for scale in steps or SHRINK_STEPS:
        small = (max(1, round(w * scale)), max(1, round(h * scale)))
        out = face if scale == 1 else cv2.resize(cv2.resize(face, small, interpolation=cv2.INTER_AREA), (w, h),
                                                 interpolation=cv2.INTER_LINEAR)
        if detail(out) <= want * over:
            return out
    return out


def _bend(image: Any, whole: Any, src_kps: Any, dst_kps: Any, back: Any, size: tuple[int, int],
          reach: float = 0.3) -> Any:
    """image (the source photo) moved onto the target by `whole` (turned, scaled, moved), and
    bent so the five points land where the target's are: the eyes on its eyes, the mouth's
    corners on its mouth's. A thin-plate spline through those points and a ring round the face
    that follows `whole`, so only the face bends and its outline stays smooth. A point that
    would move far (a very different face) moves only part of the way (`reach` eye distances at
    most), so nothing tears."""
    import cv2
    import numpy as np

    w, h = size
    placed = cv2.warpAffine(image, whole[:2], (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    if src_kps is None or dst_kps is None:
        return placed
    to_target = lambda pts: np.asarray(pts, np.float64) @ whole[:2, :2].T + whole[:2, 2]
    moved = to_target(src_kps)  # where the source's points land without bending
    dst = np.asarray(dst_kps, np.float64)
    eyes = max(1.0, float(np.linalg.norm(dst[1] - dst[0])))
    shift = dst - moved
    far = np.linalg.norm(shift, axis=1, keepdims=True)
    dst = moved + shift * np.minimum(1.0, reach * eyes / np.maximum(far, 1e-6))
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    ring = np.column_stack([64 + 64 * np.cos(angles), 70 + 76 * np.sin(angles)]) @ back[:, :2].T + back[:, 2]
    # Target points -> source points: what is drawn at each target pixel.
    inverse = np.linalg.inv(whole)
    from_target = lambda pts: np.asarray(pts, np.float64) @ inverse[:2, :2].T + inverse[:2, 2]
    ctrl = np.vstack([dst, ring])
    goal = np.vstack([np.asarray(src_kps, np.float64), from_target(ring)])
    n = len(ctrl)

    def u(d2: Any) -> Any:
        return np.where(d2 > 0, d2 * np.log(np.maximum(d2, 1e-12)), 0.0)

    k = u(((ctrl[:, None, :] - ctrl[None, :, :]) ** 2).sum(-1)) + np.eye(n) * 1e-3 * eyes * eyes
    pmat = np.hstack([np.ones((n, 1)), ctrl])
    system = np.zeros((n + 3, n + 3))
    system[:n, :n], system[:n, n:], system[n:, :n] = k, pmat, pmat.T
    rhs = np.zeros((n + 3, 2))
    rhs[:n] = goal
    coef = np.linalg.solve(system, rhs)
    x0, y0 = np.maximum(0, np.floor(ring.min(0)).astype(int))
    x1, y1 = np.minimum([w, h], np.ceil(ring.max(0)).astype(int) + 1)
    if x1 <= x0 or y1 <= y0:
        return placed
    ys, xs = np.mgrid[y0:y1, x0:x1]
    pts = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    maps = np.zeros((len(pts), 2))
    for i in range(0, len(pts), 65536):  # in parts: a big face would need a lot of memory at once
        part = pts[i:i + 65536]
        d2 = ((part[:, None, :] - ctrl[None, :, :]) ** 2).sum(-1)
        maps[i:i + 65536] = u(d2) @ coef[:n] + coef[n] + part @ coef[n + 1:]
    map_x = maps[:, 0].reshape(xs.shape).astype(np.float32)
    map_y = maps[:, 1].reshape(xs.shape).astype(np.float32)
    placed[y0:y1, x0:x1] = cv2.remap(image, map_x, map_y, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    return placed


def _relight(face: Any, photo: Any, mask: Any, reach: float) -> Any:
    """face with the light and shadow of the face in photo: its broad brightness (which side is
    lit, where the shadows fall) is taken from photo, its fine detail (skin, eyes, lines) kept.
    No new detail is drawn."""
    import cv2
    import numpy as np

    sigma = max(2.0, reach / 5)
    a = cv2.cvtColor(face, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    weight = cv2.GaussianBlur((mask > 127).astype(np.float32), (0, 0), sigma)
    if weight.max() <= 0:
        return face

    def broad(channel: Any) -> Any:  # a blur that only averages inside the face
        return cv2.GaussianBlur(channel * (mask > 127), (0, 0), sigma) / np.maximum(weight, 1e-3)

    change = np.clip(broad(b[..., 0]) - broad(a[..., 0]), -40, 40)
    # Faded out at the mask's edge, so no line shows where the light change stops.
    fade = cv2.GaussianBlur(cv2.erode((mask > 127).astype(np.float32), np.ones((3, 3), np.uint8), iterations=max(1, round(sigma / 2))), (0, 0), sigma / 2)
    a[..., 0] = np.clip(a[..., 0] + change * fade, 0, 255)
    return cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _fill_far_side(placed: Any, image: Any, points: Any, landing: Any, target_kps: Any,
                   most: float | None = None) -> tuple[Any, Any]:
    """placed (the face in `image`, with its five `points`, put on the target so they land at
    `landing`) with the side of the face it was turned away from filled from its other side,
    mirrored: a face photographed from the side shows little of one cheek, eye and the side of
    the nose, and on a head looking more to the front that side would be stretched and blurred
    (or be the background). The mirrored side is bent so its eyes, nose and mouth land on the
    same points; the more the face turns away and the less the target does, the more of it.
    Returns the face and where it was filled (0..1)."""
    import cv2
    import numpy as np

    none = np.zeros(placed.shape[:2], np.float32)
    if points is None or landing is None or target_kps is None:
        return placed, none
    t_src = turn(points)
    most = far_side_amount("LOCAL_FAR_SIDE", FAR_SIDE) if most is None else min(1.0, max(0.0, float(most)))
    amount = float(np.clip((abs(t_src) - abs(turn(target_kps))) / 0.3, 0, 1)) * most
    if amount < 0.05:
        return placed, none
    h, w = placed.shape[:2]
    other = np.ascontiguousarray(image[:, ::-1])
    other_kps = _mirror(points, image.shape[1])
    back = cv2.invertAffineTransform(_matrix(landing, SIZE))
    whole = np.vstack([back, [0, 0, 1]]) @ np.vstack([_matrix(other_kps, SIZE), [0, 0, 1]])
    # The same face, so its points may move all the way: eyes on eyes, no double nose.
    mirrored = _bend(other, whole, other_kps, landing, back, (w, h), reach=1.0)
    # Which side: the one the nose points to (turned away), past the nose.
    pts = np.asarray(landing, np.float64)
    eyes, mouth = (pts[0] + pts[1]) / 2, (pts[3] + pts[4]) / 2
    down = (mouth - eyes) / max(1e-6, float(np.linalg.norm(mouth - eyes)))
    across = np.array([down[1], -down[0]])  # towards the picture's right
    ys, xs = np.mgrid[0:h, 0:w]
    side = ((xs - pts[2][0]) * across[0] + (ys - pts[2][1]) * across[1]) * (1.0 if t_src > 0 else -1.0)
    span = 0.18 * max(1.0, float(np.linalg.norm(pts[1] - pts[0])))
    # Only where that side is missing: outside the face's own outline (the background or the
    # dark beside a cheek turned away), from the eyes down, where the mirrored side is face.
    # Where the side shows it stays: two half faces blended would show two eyes, two noses.
    oval = cv2.warpAffine(_shape(SIZE), back, (w, h), borderValue=0)
    missing = (_skin_outline(mirrored, oval) & ~_skin_outline(placed, oval)).astype(np.float32) / 255
    below = ((xs - eyes[0]) * down[0] + (ys - eyes[1]) * down[1]) > 0
    # A little into the face too: its old edge (the shadow of a cheek turned away) goes.
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(span) | 1, int(span) | 1))
    missing = cv2.dilate(missing * below, grow) * (oval > 0)
    missing = cv2.GaussianBlur(missing, (0, 0), max(1.0, span / 2))
    weight = np.clip(side / span, 0, 1) * missing * amount
    return (placed * (1 - weight[..., None]) + mirrored * weight[..., None]).round().astype(np.uint8), weight


def far_side_amount(name: str, default: float) -> float:
    """How much of a hidden side is filled (0..1), as the setting `name` asks; `default` when
    it is not set or not a number. Held to 0..1: above 1 the mirrored side was blended past
    itself (its colours pushed beyond both sides'), below 0 the other way."""
    import math

    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        value = default
    return min(1.0, max(0.0, value)) if math.isfinite(value) else default


# How much of a hidden side is taken from the other side, at most (see _fill_far_side), in
# "paste"; LOCAL_FAR_SIDE=0 turns it off there (the head swap has its own, HEAD_FAR_SIDE). It mends the look (no room where a cheek should be) more than
# the likeness: faces are not quite symmetric, and on a meme looking to the front, ArcFace read
# the head 0.63 alike to another photo of the person with it, 0.68 without.
FAR_SIDE = 1.0
# The head swap keeps the head as its photo shows it (the user's choice): nothing filled
# unless LOCAL_HEAD_FAR_SIDE (0..1) or the caller (head's far_side) asks for it.
HEAD_FAR_SIDE = 0.0


def paste(target: Image.Image, source: Image.Image, everyone: bool = False, person: str | None = None,
          source_person: str | None = None) -> tuple[Image.Image, Image.Image]:
    """`target` with the face of the person in `source` itself (its pixels: their expression,
    skin and look; nothing is drawn by a model) put on its biggest face (or the one at `person`), or every face with
    `everyone`: turned, scaled and moved to sit where that face is, bent so its eyes, nose and
    mouth land on that face's, given that face's colour, light and shadow and sharpness, its
    edge blended in (Poisson blending). Returns the picture and where the face was put."""
    import cv2
    import numpy as np

    src_face, targets = _faces(target, source, person, source_person)
    src = np.asarray(source.convert("RGB"))
    kps = src_face.get("kps")
    mirrored = np.ascontiguousarray(src[:, ::-1])
    out = np.asarray(target.convert("RGB")).copy()
    h, w = out.shape[:2]
    changed = np.zeros((h, w), dtype=np.uint8)
    for face in targets if everyone else targets[:1]:
        back = cv2.invertAffineTransform(_matrix(face.get("kps"), SIZE))
        # A face turned the other way is mirrored, so it looks the way the head is turned.
        if kps is not None and face.get("kps") is not None and turn(kps) * turn(face["kps"]) < -0.01:
            image, m_src = mirrored, _matrix(_mirror(kps, src.shape[1]), SIZE)
        else:
            image, m_src = src, _matrix(kps, SIZE)
        # source -> upright face -> this face, then bent to fit this face's points
        whole = np.vstack([back, [0, 0, 1]]) @ np.vstack([m_src, [0, 0, 1]])
        src_kps = _mirror(kps, src.shape[1]) if image is mirrored else kps
        placed = _bend(image, whole, src_kps, face.get("kps"), back, (w, h))
        placed, _ = _fill_far_side(placed, image, src_kps, face.get("kps"), face.get("kps"))
        # The face's skin up to the hairline, and always its middle, brows to chin: what the
        # target had there (glasses, its eyes) must not show through.
        core = cv2.warpAffine(_core(SIZE), back, (w, h), borderValue=0)
        mask = _skin_outline(placed, cv2.warpAffine(_shape(SIZE), back, (w, h), borderValue=0)) | core
        inner = cv2.warpAffine(_shape(SIZE, 0.8), back, (w, h), borderValue=0)
        placed = _match_colour(placed, out, inner, inner, 1.0)
        placed = _relight(placed, out, mask, float(np.sqrt(np.count_nonzero(mask > 127))))
        placed = _match_sharpness(placed, out, inner)
        ys, xs = np.nonzero(mask > 127)
        if not len(ys):
            continue
        mask = (mask > 127).astype(np.uint8) * 255
        mask[[0, -1], :] = 0
        mask[:, [0, -1]] = 0
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        out = cv2.seamlessClone(placed, out, mask, (int((x0 + x1 + 1) // 2), int((y0 + y1 + 1) // 2)), cv2.NORMAL_CLONE)
        changed = np.maximum(changed, mask)
    return Image.fromarray(out), Image.fromarray(changed)


# A head in its own frame: the upright 128 px face in the middle of a canvas three times as
# big, so the hair above and beside it fits.
HEAD = 3 * SIZE


def _head_matrix(kps: Any) -> Any:
    """3x3: the photo -> the head frame (see HEAD)."""
    import numpy as np

    m = np.vstack([_matrix(kps, SIZE), [0, 0, 1]])
    return np.array([[1, 0, SIZE], [0, 1, SIZE], [0, 0, 1]], dtype=np.float64) @ m


def _head_area(person: Any, _unused: Any = None) -> Any:
    """The head in the head frame: the person (their mask, warped into it) round the face,
    down to the chin, without a hand or a phone held beside it."""
    import cv2
    import numpy as np

    area = person.copy()
    # The head's room: an oval round the face, from the chin to well above the brows.
    room = np.zeros_like(area)
    cv2.ellipse(room, (SIZE + 64, SIZE + 40), (78, 100), 0, 0, 360, 255, -1)
    room[SIZE + 60:] = 0  # below the eyes only the face itself: no shoulder, no collar
    cv2.ellipse(room, (SIZE + 64, SIZE + 66), (50, 62), 0, 0, 360, 255, -1)
    area &= room
    area[SIZE + 124:] = 0  # below the chin is the neck: kept from the photo
    # What is joined to the face, after cutting thin links (a hand touching the hair).
    cut = cv2.erode(area, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    count, labels = cv2.connectedComponents(cut)
    middle = labels[SIZE + 64, SIZE + 64]
    if count < 2 or middle == 0:
        return area
    keep = cv2.dilate((labels == middle).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return area & keep


NECK_GAP = 6.0  # Lab distance between the new face's skin and the old neck worth toning
NECK_SKIN = 22.0  # Lab distance from the old neck's skin: further is a collar or clothes, left as it is
NECK_TONE = 0.8  # how far the neck just under the chin goes to the new face's skin


def _tone_neck(out: Any, photo: Any, placed: Any, face_mask: Any, old_frame: Any, person: Any) -> Any:
    """out (float RGB) with the old neck just under the new head's chin toned to the new face's
    skin, fading out down the neck: the neck stays the photo's (see _head_area), and a new face
    lighter or redder than the old one met it in a line at the chin. Only the neck's skin: a
    collar or clothes (far from its colour) are left. Nothing when they are alike (NECK_GAP),
    or when what shows under the old face is not of its skin (a high collar, no neck)."""
    import cv2
    import numpy as np

    h, w = out.shape[:2]
    frame = np.zeros((HEAD, HEAD), np.float32)
    fall = np.linspace(1.0, 0.0, 64, dtype=np.float32)[:, None]
    frame[SIZE + 118:SIZE + 182, SIZE + 30:SIZE + 98] = fall  # under the chin, down the neck
    weight = cv2.warpAffine(frame, old_frame[:2], (w, h), flags=cv2.INTER_LINEAR)
    low = np.zeros((HEAD, HEAD), np.uint8)
    low[SIZE + 150:SIZE + 182, SIZE + 40:SIZE + 88] = 1  # below the chin's shadow: the neck itself
    low = (cv2.warpAffine(low, old_frame[:2], (w, h), flags=cv2.INTER_NEAREST) > 0) & (person > 127)
    face = face_mask > 127
    if np.count_nonzero(low) < 16 or np.count_nonzero(face) < 16:
        return out
    old = cv2.cvtColor(photo, cv2.COLOR_RGB2LAB).astype(np.float32)
    new_skin = np.median(cv2.cvtColor(placed, cv2.COLOR_RGB2LAB).astype(np.float32)[face], axis=0)
    neck = np.median(old[low], axis=0)
    cheeks = np.zeros((HEAD, HEAD), np.uint8)
    cheeks[SIZE + 50:SIZE + 95, SIZE + 34:SIZE + 94] = 1  # the old face, between the eyes and the chin
    cheeks = (cv2.warpAffine(cheeks, old_frame[:2], (w, h), flags=cv2.INTER_NEAREST) > 0) & (person > 127)
    if np.count_nonzero(cheeks) < 16 or float(np.linalg.norm(np.median(old[cheeks], axis=0) - neck)) > NECK_SKIN:
        return out  # no neck showing under the old face (a high collar, a scarf): not skin, left
    delta = new_skin - neck
    if float(np.linalg.norm(delta)) < NECK_GAP:
        return out
    now = cv2.cvtColor(np.clip(out, 0, 255).round().astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    skin = (np.linalg.norm(now - neck, axis=2) < NECK_SKIN) & (person > 127) & (weight > 0)
    now[skin] += delta * (weight[skin] * NECK_TONE)[:, None]
    toned = cv2.cvtColor(np.clip(now, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    out = out.copy()
    out[skin] = toned[skin]  # only the neck's skin: the rest is not taken through Lab and back
    return out


HEAD_WIDE = (105, 130)  # the head frame: how far big old hair may reach round the head and be cleared
EAR_BAND = 74  # the head frame: below the eyes, how far from the face's middle an old ear may stick out


def _old_head_area(person: Any) -> Any:
    """The old head to clear, in the head frame: _head_area, and the person joined to it
    beyond the head's room: big hair round it above the eyes (HEAD_WIDE) and the ears beside
    the face down to the mouth (EAR_BAND). Left, they showed round a smaller new head. A hand
    held beside the face, joined to it only thinly, is cut off as in _head_area; nothing
    below the mouth is taken (the shoulders, the neck)."""
    import cv2
    import numpy as np

    area = _head_area(person)
    wide = np.zeros_like(person)
    cv2.ellipse(wide, (SIZE + 64, SIZE + 30), HEAD_WIDE, 0, 0, 360, 255, -1)
    wide[SIZE + 60:] = 0
    wide[SIZE + 60:SIZE + 100, SIZE + 64 - EAR_BAND:SIZE + 64 + EAR_BAND] = 255
    wide &= person
    cut = cv2.erode(wide, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    count, labels = cv2.connectedComponents(cut)
    middle = labels[SIZE + 40, SIZE + 64]  # between the brows
    if count < 2 or middle == 0:
        return area
    joined = cv2.dilate((labels == middle).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return area | (joined & wide)


def clear_plain(image: Any, mask: Any) -> Any:
    """image with the area in mask filled from what is around it (OpenCV's inpainting, no
    model): a blank where the old head was."""
    import cv2

    return cv2.inpaint(image, mask, 5, cv2.INPAINT_TELEA)


def _fill_up(image: Any, mask: Any) -> Any:
    """image with each column of mask filled from the first pixel under it: what is under a
    chin (a beard) becomes the collar or shirt below it, not the wall beside it."""
    import numpy as np

    out = image.copy()
    h = mask.shape[0]
    for x in np.flatnonzero(mask.any(axis=0)):
        rows = np.flatnonzero(mask[:, x])
        out[rows, x] = image[min(h - 1, rows[-1] + 1), x]
    # Smoothed sideways inside the area, so a tie or a collar edge below does not run up
    # in stripes.
    import cv2

    width = max(3, int(np.sqrt(np.count_nonzero(mask)) / 4)) | 1
    soft = cv2.blur(out, (width, 1))
    return np.where(mask[..., None] > 0, soft, image)


# The user's own fit of a new head, at most: moved by up to the face's size, 0.6 to 1.6 times
# as big, turned up to 45 degrees.
ADJUST = {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "scale": (0.6, 1.6), "angle": (-45.0, 45.0)}


def _adjusted(adjust: dict[str, float] | None) -> Any:
    """The head frame moved, scaled and turned round the face's middle by `adjust` (see head)."""
    import numpy as np

    a = {"x": 0.0, "y": 0.0, "scale": 1.0, "angle": 0.0, **(adjust or {})}
    for key, (low, high) in ADJUST.items():
        a[key] = float(np.clip(float(a[key]), low, high))
    cx, cy = SIZE + 64, SIZE + 64
    t = np.radians(a["angle"])
    c, s = np.cos(t) * a["scale"], np.sin(t) * a["scale"]
    # frame point p -> c + R S (p - c) + shift, as the frame the old head's frame is moved by
    move = np.array([[c, -s, cx - c * cx + s * cy + a["x"] * SIZE],
                     [s, c, cy - s * cx - c * cy + a["y"] * SIZE],
                     [0, 0, 1]], np.float64)
    return move


def head(target: Image.Image, source: Image.Image, everyone: bool = False,
         clear: Callable[[Any, Any], Any] | None = None, person: str | None = None,
         source_person: str | None = None, adjust: dict[str, float] | None = None,
         far_side: float | None = None) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image]:
    """`target` with the head of the person in `source` (hair and face, its own pixels) on its
    biggest head (or the one at `person`), or every head with `everyone`. First the old head is taken away: the head,
    down to under the chin (a beard), is cleared: filled from the room around it, and under
    the chin from the clothes below, then given to `clear(image, mask)` if there is one to be
    drawn again; nothing of it shows round the new one. Then the new head is put on,
    turned, scaled and moved to sit where the old one was (mirrored when it looks the other
    way), with the old face's colour, light and sharpness; a side of the face the photo does
    not show is filled from its other side (_fill_far_side). Returns the picture, where the
    new head is, what was cleared and where a side was filled (white).
    adjust: the user's own fit (see ADJUST): x, y moved by that share of the face's size
    (right, down), scale, angle in degrees (clockwise). far_side: how much of a side the photo
    does not show is filled (0..1); None: LOCAL_HEAD_FAR_SIDE, else HEAD_FAR_SIDE (off)."""
    import cv2
    import numpy as np

    import faces

    fill = far_side_amount("LOCAL_HEAD_FAR_SIDE", HEAD_FAR_SIDE) if far_side is None else far_side
    src_face, targets = _faces(target, source, person, source_person)
    kps = src_face.get("kps")
    if kps is None:
        raise SwapError("yüzün duruşu okunamadı; yüzün daha net göründüğü bir fotoğraf dene")
    src = np.asarray(source.convert("RGB"))
    src_person = np.asarray(faces.person_mask(source.convert("RGB")))
    photo = np.asarray(target.convert("RGB")).copy()
    h, w = photo.shape[:2]
    person = np.asarray(faces.person_mask(target.convert("RGB")))
    shift = np.array([[1, 0, SIZE], [0, 1, SIZE], [0, 0, 1]], np.float64)
    heads = []
    old_all = np.zeros((h, w), dtype=np.uint8)
    under_all = np.zeros((h, w), dtype=np.uint8)
    for face in targets if everyone else targets[:1]:
        if face.get("kps") is None:
            continue
        # The head as it is in its photo: its pose, the way it looks, not mirrored; only
        # tilted, scaled and moved to sit on this neck.
        image, mask_src, points = src, src_person, kps
        to_frame = _head_matrix(points)
        frame = (HEAD, HEAD)
        old_frame = np.linalg.inv(_head_matrix(face["kps"]))  # where the old head is
        from_frame = old_frame @ _adjusted(adjust)  # where the new one goes
        whole = from_frame @ to_frame  # source -> target
        placed = cv2.warpAffine(image, whole[:2], (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        landing = np.asarray(points, np.float64) @ whole[:2, :2].T + whole[:2, 2]
        placed, filled = _fill_far_side(placed, image, points, landing, face["kps"], fill)
        new = cv2.warpAffine(_head_area(cv2.warpAffine(mask_src, to_frame[:2], frame, flags=cv2.INTER_NEAREST)),
                             from_frame[:2], (w, h), flags=cv2.INTER_LINEAR)
        new = cv2.erode((new > 127).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))  # no halo of the old background
        old = cv2.warpAffine(_old_head_area(cv2.warpAffine(person, np.linalg.inv(old_frame)[:2], frame, flags=cv2.INTER_NEAREST)),
                             old_frame[:2], (w, h), flags=cv2.INTER_NEAREST)
        chin = np.zeros(frame, np.uint8)
        cv2.ellipse(chin, (SIZE + 64, SIZE + 128), (46, 26), 0, 0, 360, 255, -1)
        under = cv2.warpAffine(chin, old_frame[:2], (w, h), flags=cv2.INTER_NEAREST) & person
        old_all |= old
        under_all |= under
        # Colour, light and sharpness from the face that was there (before it is cleared).
        to_photo = (from_frame @ shift)[:2]
        inner = cv2.warpAffine(_shape(SIZE, 0.8), to_photo, (w, h), borderValue=0)
        old_inner = cv2.warpAffine(_shape(SIZE, 0.8), (old_frame @ shift)[:2], (w, h), borderValue=0)
        placed = _match_colour(placed, photo, inner, old_inner, 0.7)
        face_mask = new & cv2.warpAffine(_shape(SIZE), to_photo, (w, h), borderValue=0)
        placed = _relight(placed, photo, face_mask, float(np.sqrt(max(1, np.count_nonzero(face_mask)))))
        placed = _match_sharpness(placed, photo, new)
        heads.append((placed, new, filled, face_mask, old_frame))
    if not heads:
        raise SwapError("düzenlenen fotoğraftaki yüzün duruşu okunamadı")
    # A little past the old head's outline: an ear or hair at its edge must not show beside
    # a narrower new head.
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    under_all = cv2.dilate(under_all, grow) & ~cv2.dilate(old_all, grow)
    cleared = cv2.dilate(old_all, grow)
    # Under the chin: the clothes below carried up; the head: the room around it drawn in.
    # Then `clear` may draw the whole cleared area again (the inpainting model).
    out = clear_plain(_fill_up(photo, under_all), cleared)
    cleared |= under_all
    if clear is not None:
        out = clear(out, cleared)
    out = np.asarray(out).astype(np.float32)
    new_all = np.zeros((h, w), dtype=np.float32)
    filled_all = np.zeros((h, w), dtype=np.float32)
    for placed, new, filled, face_mask, old_frame in heads:
        alpha = cv2.GaussianBlur(new.astype(np.float32) / 255.0, (0, 0), max(1.0, np.sqrt(np.count_nonzero(new)) / 120))
        out = _tone_neck(out, photo, placed, face_mask, old_frame, person)  # the old neck, before the head covers its top
        out = out * (1 - alpha[..., None]) + placed.astype(np.float32) * alpha[..., None]
        new_all = np.maximum(new_all, alpha)
        filled_all = np.maximum(filled_all, filled * alpha)
    picture = Image.fromarray(np.clip(out, 0, 255).round().astype(np.uint8))
    as_mask = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return picture, as_mask(new_all), Image.fromarray(cleared), as_mask(filled_all)
