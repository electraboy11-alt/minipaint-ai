"""Saçı düzelt: the rough bits round hair taken away, without drawing anything new.

A swap puts the person's own hair on (faceswap.put_hair) and the model draws its edge; what
can stay rough there: a light line just outside the hair (a halo, where the cut-out met the
photo), small curls and specks not joined to the head, and a hard cut edge. `clean` takes
each away given the hair (bool) and the eye distance: halo and specks filled from what is
round them (OpenCV inpainting, no model), the edge softened by a pixel or two with the
photo's grain put back. `fix` finds the faces and their hair (faces, BiSeNet) and cleans
each; the photo is never sent anywhere.
"""

from __future__ import annotations

import io
from typing import Any

from PIL import Image

# A speck: not joined to the head's hair and at most this many eye distances squared big.
SPECK = 0.35
# The halo: looked for this far outside the hair (eye distances), lighter than what is beyond
# it by at least HALO_LIGHTER (Lab L), and than the hair.
HALO_REACH = 0.06
HALO_LIGHTER = 6.0


def clean(rgb: Any, hair: Any, span: float, keep_out: Any | None = None) -> tuple[Any, dict[str, int]]:
    """rgb (H x W x 3 uint8) with the rough bits round `hair` (bool) taken away; span: the eye
    distance in pixels; keep_out (bool): never changed (the face's skin, eyes: the forehead
    under a fringe is lighter than the background too). Returns the picture and how many
    pixels each fix changed (all 0: nothing rough was found, the picture as it was)."""
    import cv2
    import numpy as np

    out = rgb.copy()
    hair = hair.astype(bool)
    keep_out = np.zeros(hair.shape, bool) if keep_out is None else keep_out.astype(bool)
    report = {"specks": 0, "halo": 0, "edge": 0}
    count, labels, stats, _ = cv2.connectedComponentsWithStats(hair.astype(np.uint8), connectivity=8)
    if count < 2:
        return out, report
    main_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    main = labels == main_label
    # 1. Specks: small hair not joined to the head's, filled from round them.
    small = max(4, round(SPECK * span * span))
    specks = np.zeros(hair.shape, bool)
    for k in range(1, count):
        if k != main_label and stats[k, cv2.CC_STAT_AREA] <= small:
            specks |= labels == k
    specks &= ~keep_out
    if specks.any():
        fill = cv2.dilate(specks.astype(np.uint8), np.ones((3, 3), np.uint8))
        fill &= (~keep_out).astype(np.uint8)
        out = cv2.inpaint(out, fill, 3, cv2.INPAINT_TELEA)
        report["specks"] = int(fill.sum())
    # 2. The halo: just outside the hair, lighter than both the hair and what lies beyond.
    r = max(2, round(span * HALO_REACH))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    near = cv2.dilate(main.astype(np.uint8), disc) > 0
    far = cv2.dilate(main.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * r + 1,) * 2)) > 0
    ring = near & ~main & ~keep_out
    beyond = far & ~near & ~keep_out & ~hair
    light = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    if ring.any() and beyond.sum() >= 20:
        # What lies beyond, near each pixel: the background can be light on one side, dark on the other.
        weight = cv2.GaussianBlur(beyond.astype(np.float32), (0, 0), 2 * r)
        local = cv2.GaussianBlur(light * beyond, (0, 0), 2 * r) / np.maximum(weight, 1e-3)
        hair_light = float(np.median(light[main]))
        halo = ring & (weight > 1e-3) & (light > local + HALO_LIGHTER) & (light > hair_light + HALO_LIGHTER)
        if halo.sum() >= 3:
            fill = cv2.dilate(halo.astype(np.uint8), np.ones((3, 3), np.uint8)) & (~main).astype(np.uint8) & (~keep_out).astype(np.uint8)
            out = cv2.inpaint(out, fill, 3, cv2.INPAINT_TELEA)
            report["halo"] = int(fill.sum())
    # 3. The edge: a hard cut softened by a pixel or two, the photo's grain put back on it.
    inner = cv2.erode(main.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    outer = cv2.dilate(main.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    band = (outer & ~inner) & ~keep_out
    if band.any():
        soft = cv2.GaussianBlur(out, (0, 0), 0.8)
        grain = out.astype(np.float32) - cv2.GaussianBlur(out, (0, 0), 1.5).astype(np.float32)
        noise = float(np.std(grain[~band])) if (~band).any() else 0.0
        rng = np.random.default_rng(0)
        softened = soft.astype(np.float32) + rng.normal(0.0, 0.5 * noise, out.shape[:2])[..., None]
        moved = np.where(band[..., None], np.clip(softened, 0, 255), out.astype(np.float32))
        report["edge"] = int(band.sum())
        out = moved.round().astype(np.uint8)
    return out, report


def words(report: dict[str, int]) -> str:
    """What was done, said under the result: what was rough and taken away, or that nothing was."""
    done = []
    if report.get("halo"):
        done.append("saçın kenarındaki açık çizgi silindi")
    if report.get("specks"):
        done.append("kafaya bağlı olmayan küçük saç parçaları silindi")
    if not done:
        return ("Saçta belirgin bir pürüz bulamadım (açık kenar çizgisi ya da kopuk parça yok); "
                "yalnızca kenarı bir piksel yumuşatıldı.")
    return "Saç düzeltildi: " + ", ".join(done) + "; kenar bir piksel yumuşatıldı."


def _person_parts(rgb: Any, kps: Any) -> Any | None:
    """Everything the face parser reads as the person but not hair (skin, ears, eyes, neck,
    clothes...), a pixel wider; None without the model. An ear beside the hair is lighter than
    the hair and the wall: without this it was taken for a halo."""
    import cv2
    import numpy as np

    import faceswap

    got = None
    for zoom in (1.0, faceswap.HAIR_ZOOM):
        read = faceswap._parts(rgb, kps, zoom)
        if read is None:
            return None
        m, parts = read
        on = ((parts != 0) & (parts != faceswap.HAIR_LABEL)).astype(np.uint8) * 255
        back = cv2.warpAffine(on, cv2.invertAffineTransform(m), (rgb.shape[1], rgb.shape[0]),
                              flags=cv2.INTER_LINEAR, borderValue=0) > 127
        got = back if got is None else got | back
    return cv2.dilate(got.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def fix(picture: Image.Image) -> tuple[bytes, dict[str, int]]:
    """Every face's hair in picture cleaned (see clean): the PNG and the pixels each fix
    changed, summed. Raises ValueError when no face or no hair is found."""
    import numpy as np

    import faces
    import faceswap

    rgb = np.asarray(picture.convert("RGB")).copy()
    found = [f for f in faces.find(picture.convert("RGB")) if f.get("kps") is not None]
    if not found:
        raise ValueError("fotoğrafta yüz bulamadım")
    total = {"specks": 0, "halo": 0, "edge": 0}
    any_hair = False
    for face in found:
        hair = faceswap.hair_mask(Image.fromarray(rgb), face["kps"])
        if hair is None or not hair.any():
            continue
        any_hair = True
        person = _person_parts(rgb, face["kps"])  # face, ears, neck, clothes: never touched
        span = float(np.linalg.norm(np.subtract(face["kps"][1], face["kps"][0])))
        rgb, report = clean(rgb, hair, span, person)
        for k in total:
            total[k] += report[k]
    if not any_hair:
        raise ValueError("fotoğrafta saç bulamadım")
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue(), total
