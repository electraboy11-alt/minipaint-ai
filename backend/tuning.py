"""Training mode: the settings of a feature searched against examples the user gives, and
the best kept as that feature's new defaults. No model learns anything; only these numbers
change, and "varsayılana dön" puts them back.

An example is the photo to change, for "swap" the face photo too, and optionally the
result the user wants (a target, e.g. made with another app). Each try runs the feature on
every example at the fast speed, drawn small (TRY_SIDE), with a set of values, scores what
comes out (score), and the search (Optuna's TPE when it is installed, else random tries
around the best so far) picks the next values. The first try is always the current
settings. At the end the best few and the current settings are made once more at the
user's own speed and size and ranked by that, so the best shown is never worse than what
the user has now, as it will really come out.

Scores, each 0..1:
    identity  the drawn face against the person (ArcFace): for swap the face photo's
              person, for expression the photo's own person; on the common scale
              (faceswap.scaled: 0 as alike as strangers, 1 as two photos of one person)
    judge     the same by the second judge (SFace), which had no part in making the face
    scene     outside the face, against the target: structure (SSIM on a small grey copy)
              and colour (Lab means): light, blur and colour of the whole picture
    face      the face's own part against the target's (SSIM): its expression, its look
With no target, the score is identity alone.

This runs inside the model process (local_worker.py "tune"); the values are kept in
backend/tuned.json, read again on every request.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import random
from typing import Any, Callable, Iterator

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TUNED = os.path.join(HERE, "tuned.json")
MAX_TRIALS = 40
MAX_EXAMPLES = 5
TOP = 3
# Tries are drawn this small (and at the fast speed): about twice as quick as 512. A picture
# drawn at another size is another picture, so the best TOP and the settings in use are then
# made again at the user's own speed and size, and ranked by that (run).
TRY_SIDE = 384

# Each searched setting: (module, name, low, high); a dict setting names its key after ":".
SPACES: dict[str, dict[str, tuple[str, str, float, float]]] = {
    "swap": {
        "redraw_strength": ("local_ai", "REDRAW_STRENGTH", 0.5, 0.85),
        "blend": ("local_ai", "SWAP_BLEND", 0.1, 0.5),
        "pose_scale": ("local_ai", "POSE_SCALE", 0.8, 1.6),
        "tone": ("faceswap", "TONE", 0.5, 1.0),
    },
    "expression": {
        "strength": ("local_ai", "EXPRESSION_STRENGTH:", 0.6, 0.98),
        "alike": ("local_ai", "EXPRESSION_ALIKE", 0.35, 0.65),
        "fade": ("local_ai", "EXPRESSION_FADE", 0.03, 0.12),
        "pose_scale": ("local_ai", "EXPRESSION_POSE_SCALE", 0.5, 1.2),
        "reach": ("local_ai", "EXPRESSION_REACH", 0.03, 0.12),
    },
}
# identity is split between the two judges: ArcFace (identity), which the swapper's faces are
# written for and so reads them alike too readily, and SFace (judge), which had no part in
# making them. Without the second model its share goes to the rest (score).
WEIGHTS = {"swap": {"identity": 0.3, "judge": 0.3, "scene": 0.25, "face": 0.15},
           "expression": {"identity": 0.2, "judge": 0.2, "scene": 0.2, "face": 0.4}}


def _module(name: str) -> Any:
    import importlib

    return importlib.import_module(name)


def _get(module: str, name: str) -> float:
    mod = _module(module)
    if name.endswith(":"):
        return float(getattr(mod, name[:-1])[""])
    return float(getattr(mod, name))


def _set(module: str, name: str, value: float) -> None:
    mod = _module(module)
    if name.endswith(":"):
        getattr(mod, name[:-1])[""] = value
    else:
        setattr(mod, name, value)


def current(mode: str) -> dict[str, float]:
    """The values in use now (the code's own, or the saved ones while applied)."""
    return {key: round(_get(m, n), 4) for key, (m, n, _, _) in SPACES[mode].items()}


def checked(mode: str, values: Any) -> dict[str, float]:
    """`values` held to `mode`'s settings and their ranges; others dropped."""
    if mode not in SPACES or not isinstance(values, dict):
        return {}
    out = {}
    for key, (_, _, lo, hi) in SPACES[mode].items():
        v = values.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v:
            out[key] = round(min(hi, max(lo, float(v))), 4)
    return out


def saved(mode: str, path: str = TUNED) -> dict[str, float]:
    try:
        with open(path, encoding="utf-8") as f:
            return checked(mode, (json.load(f) or {}).get(mode))
    except (OSError, ValueError, AttributeError):
        return {}


# Opt-in profiles (LOCAL_SWAP_PROFILE in backend/.env): settings that go over the saved ones
# (tuned.json, kept as it is) while the profile is on. "natural": the head drawn more lightly
# (less of the face the model's own, plastic) and its pose guide no stronger than drawn;
# what the profile does not name (tone) stays as saved.
PROFILES: dict[str, dict[str, dict[str, float]]] = {
    "natural": {"swap": {"redraw_strength": 0.5, "pose_scale": 1.0, "blend": 0.18}},
}


def profile() -> str | None:
    """The profile switched on (LOCAL_SWAP_PROFILE), None when none or an unknown one."""
    name = os.environ.get("LOCAL_SWAP_PROFILE", "").strip().lower()
    return name if name in PROFILES else None


def in_use(mode: str, path: str = TUNED) -> dict[str, float]:
    """The values a request of `mode` runs with: the saved ones, and over them the profile's."""
    values = saved(mode, path)
    name = profile()
    if name is not None:
        values.update(checked(mode, PROFILES[name].get(mode, {})))
    return values


def save(mode: str, values: dict[str, float] | None, path: str = TUNED) -> None:
    """Keeps `values` as `mode`'s defaults; None goes back to the code's own."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data = data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        data = {}
    if values is None:
        data.pop(mode, None)
    else:
        data[mode] = checked(mode, values)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


@contextlib.contextmanager
def applied(mode: str, values: dict[str, float], fast: bool = False) -> Iterator[None]:
    """`values` (checked) in use inside the block, the old ones back after it; fast: the
    fast speed and TRY_SIDE meanwhile (a try is cheaper; the best are checked again at the
    user's own speed, see run)."""
    import local_ai

    values = checked(mode, values)
    old = {key: _get(*SPACES[mode][key][:2]) for key in values}
    speed, side = local_ai.speed_override, local_ai.side_override
    try:
        for key, v in values.items():
            _set(*SPACES[mode][key][:2], v)
        if fast:
            local_ai.speed_override = "fast"
            local_ai.side_override = TRY_SIDE
        yield
    finally:
        for key, v in old.items():
            _set(*SPACES[mode][key][:2], v)
        local_ai.speed_override, local_ai.side_override = speed, side


# Scoring


def ssim(a: Any, b: Any) -> float:
    """Structural likeness (0..1) of two grey pictures of one size (float 0..255)."""
    import cv2
    import numpy as np

    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (7, 7), 1.5)  # noqa: E731
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(np.clip(s.mean(), 0, 1))


def _small(img: Image.Image, size: tuple[int, int]) -> Any:
    import numpy as np

    return np.asarray(img.convert("RGB").resize(size, Image.BILINEAR), dtype=np.float32)


def similarity(result: Image.Image, target: Image.Image, box: tuple[int, int, int, int] | None) -> dict[str, float]:
    """scene and face scores of `result` against `target` (see the module's words); the
    target is brought to the result's shape first."""
    import cv2
    import numpy as np

    side = 256
    scale = side / max(result.size)
    size = (max(8, round(result.width * scale)), max(8, round(result.height * scale)))
    a, b = _small(result, size), _small(target, size)
    grey = lambda x: x @ np.array([0.299, 0.587, 0.114], np.float32)  # noqa: E731
    mask = np.ones(size[::-1], bool)
    face = None
    if box:
        x0, y0, x1, y1 = (round(v * scale) for v in box)
        mask[max(0, y0):y1, max(0, x0):x1] = False
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            fa = cv2.resize(grey(a[y0:y1, x0:x1]), (64, 64))
            fb = cv2.resize(grey(b[y0:y1, x0:x1]), (64, 64))
            face = ssim(fa, fb)
    ga, gb = grey(a), grey(b)
    structure = ssim(np.where(mask, ga, 0).astype(np.float32), np.where(mask, gb, 0).astype(np.float32))
    lab_a = cv2.cvtColor(a.astype(np.uint8), cv2.COLOR_RGB2LAB)[mask].astype(np.float32)
    lab_b = cv2.cvtColor(b.astype(np.uint8), cv2.COLOR_RGB2LAB)[mask].astype(np.float32)
    colour = float(np.exp(-np.abs(lab_a.mean(0) - lab_b.mean(0)).sum() / 30))
    out = {"scene": round(0.6 * structure + 0.4 * colour, 4)}
    if face is not None:
        out["face"] = round(face, 4)
    return out


def score(mode: str, result: Image.Image, example: dict[str, Any]) -> dict[str, float]:
    """The parts and the total ("score") for one result."""
    import faces
    import faceswap

    found = [f for f in faces.find(result.convert("RGB")) if f.get("kps") is not None]
    parts: dict[str, float] = {}
    box = None
    if found:
        f = faceswap.pick(found, example.get("person"), "Sonuçta")
        box = (f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"])
        import numpy as np

        rgb = np.asarray(result.convert("RGB"))
        # both judges on the common scale (faceswap.scaled), for the drawn face's own detail
        detail = faceswap.face_detail(rgb, f["kps"])
        parts["detail"] = round(detail, 3)
        drawn = faceswap.face_id(rgb, f["kps"])
        parts["identity"] = round(faceswap.scaled(float(drawn @ example["who"]), "arcface", detail) / 100, 4)
        if example.get("judge") is not None:
            seen = faceswap.judge_id(rgb, f["kps"])
            if seen is not None:
                parts["judge"] = round(faceswap.scaled(float(seen @ example["judge"]), "sface", detail) / 100, 4)
    else:
        parts["identity"] = 0.0
        if example.get("judge") is not None:
            parts["judge"] = 0.0
    if example.get("target") is not None:
        parts.update(similarity(result, example["target"], box))
    weights = {k: w for k, w in WEIGHTS[mode].items() if k in parts}
    parts["score"] = round(sum(parts[k] * w for k, w in weights.items()) / sum(weights.values()), 4)
    return parts


def reference(mode: str, example: dict[str, Any]) -> Any:
    """Whom the drawn face must look like: the face photo's person (swap), else the photo's."""
    return _reference(mode, example, False)


def judge_reference(mode: str, example: dict[str, Any]) -> Any | None:
    """reference, as the second judge (SFace) reads the person; None without its model."""
    return _reference(mode, example, True)


def _reference(mode: str, example: dict[str, Any], judge: bool) -> Any:
    import faces
    import faceswap

    photo = example["face"] if mode == "swap" else example["image"]
    found = [f for f in faces.find(photo.convert("RGB")) if f.get("kps") is not None]
    if not found:
        raise ValueError("örnek fotoğrafta yüz bulunamadı")
    face = found[0] if mode == "swap" else faceswap.pick(found, example.get("person"), "Fotoğrafta")
    if judge:
        return faceswap.judge_who(photo, face, example.get("more"))
    return faceswap.who(photo, face, example.get("more"))


def made(mode: str, example: dict[str, Any]) -> Image.Image:
    import local_ai

    if mode == "swap":
        png = local_ai.swap(example["image"], example["face"], False, "swap", example.get("person"), None, False, None, False,
                            example.get("more"), example.get("hair") or "")
    else:
        png = local_ai.express(example["image"], example.get("expression") or "happy", example.get("person"),
                               example.get("level") or "")
    return Image.open(io.BytesIO(png)).convert("RGB")


# The search


class _Search:
    """Optuna's TPE when installed; else random tries, then tries around the best so far."""

    def __init__(self, mode: str, seed: int = 7):
        self.space = SPACES[mode]
        self.rng = random.Random(seed)
        self.tried: list[tuple[dict[str, float], float]] = []
        try:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            self.study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        except ImportError:
            self.study = None
        self.trial: Any = None

    def ask(self, first: dict[str, float] | None = None) -> dict[str, float]:
        if self.study is not None:
            if first:
                self.study.enqueue_trial(first)
            self.trial = self.study.ask()
            return {k: round(self.trial.suggest_float(k, lo, hi), 4) for k, (_, _, lo, hi) in self.space.items()}
        if first:
            return dict(first)
        if len(self.tried) < 5 or self.rng.random() < 0.3:
            return {k: round(self.rng.uniform(lo, hi), 4) for k, (_, _, lo, hi) in self.space.items()}
        best = max(self.tried, key=lambda t: t[1])[0]
        return {k: round(min(hi, max(lo, best[k] + self.rng.gauss(0, (hi - lo) * 0.12))), 4)
                for k, (_, _, lo, hi) in self.space.items()}

    def tell(self, values: dict[str, float], value: float) -> None:
        self.tried.append((values, value))
        if self.study is not None and self.trial is not None:
            self.study.tell(self.trial, value)


def run(mode: str, examples: list[dict[str, Any]], trials: int,
        on_trial: Callable[[int, int, float], None] = lambda i, n, best: None,
        make: Callable[[str, dict[str, Any]], Image.Image] = made) -> dict[str, Any]:
    """Tries `trials` sets of values on `examples`; {"baseline": score of the settings in
    use, "results": the TOP best [{"values", "score", "parts", "images": [PNG bytes]}]}."""
    if mode not in SPACES:
        raise ValueError("mode must be swap or expression")
    if not 1 <= len(examples) <= MAX_EXAMPLES:
        raise ValueError(f"1-{MAX_EXAMPLES} örnek ver")
    trials = max(1, min(MAX_TRIALS, int(trials)))
    for ex in examples:
        ex["who"] = reference(mode, ex)
        ex["judge"] = judge_reference(mode, ex)
    search = _Search(mode)
    start = current(mode)
    kept: list[dict[str, Any]] = []
    steps = trials + TOP + 1  # the tries, then the best and the settings in use made again
    for i in range(trials):
        values = search.ask(start if i == 0 else None)
        tried = _try(mode, values, examples, fast=True, make=make)
        search.tell(values, tried["score"] if tried else 0.0)
        if tried:
            tried["baseline"] = i == 0
            kept = sorted(kept + [tried], key=lambda r: -r["score"])[:TOP]
        on_trial(i + 1, steps, kept[0]["score"] if kept else 0.0)
    # Made again at the user's own speed and size: what each will really look like.
    again = [r["values"] for r in kept]
    if not any(_same(v, start) for v in again):
        again.append(start)
    checked_again: list[dict[str, Any]] = []
    baseline = 0.0
    for n, values in enumerate(again):
        tried = _try(mode, values, examples, fast=False, make=make)
        if tried is not None:
            tried["baseline"] = _same(values, start)
            if tried["baseline"]:
                baseline = tried["score"]
            checked_again.append(tried)
        on_trial(trials + n + 1, trials + len(again), max((r["score"] for r in checked_again), default=0.0))
    results = sorted(checked_again, key=lambda r: -r["score"])[:TOP]
    return {"baseline": round(baseline, 4), "results": results}


def _same(a: dict[str, float], b: dict[str, float]) -> bool:
    return a.keys() == b.keys() and all(abs(a[k] - b[k]) < 1e-4 for k in a)


def _try(mode: str, values: dict[str, float], examples: list[dict[str, Any]], fast: bool,
         make: Callable[[str, dict[str, Any]], Image.Image]) -> dict[str, Any] | None:
    """The examples made with `values` and scored: {"values", "score", "parts", "images"},
    or None when one of them fails (a try that fails scores nothing; the search goes on)."""
    images, parts_all = [], []
    with applied(mode, values, fast=fast):
        for ex in examples:
            try:
                out = make(mode, ex)
            except Exception:
                return None
            parts_all.append(score(mode, out, ex))
            buf = io.BytesIO()
            out.save(buf, "PNG")
            images.append(buf.getvalue())
    total = sum(p["score"] for p in parts_all) / len(parts_all)
    mean = {k: round(sum(p.get(k, 0) for p in parts_all) / len(parts_all), 4) for k in parts_all[0]}
    return {"values": values, "score": round(total, 4), "parts": mean, "images": images}
