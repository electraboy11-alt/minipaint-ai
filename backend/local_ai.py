"""Image generation and editing on this computer, without OpenAI (AI_PROVIDER=local).

The models run with Hugging Face diffusers on the NVIDIA graphics card when there is one
(CUDA), on Apple silicon (MPS), or else on the processor (slow). They are downloaded once,
by setup_local_ai.py or on the first request, into the Hugging Face cache in the user's
home folder; after that no internet connection is needed.

- generate: a text-to-image model (LOCAL_GEN_MODEL; sdxl-turbo on a graphics card,
  sd-turbo on the processor).
- edit without a mask ("make it winter"): an instruction-following editor
  (LOCAL_EDIT_MODEL, instruct-pix2pix).
- edit with a mask (alpha 0 = area to change): a model made for filling in a painted area
  (LOCAL_INPAINT_MODEL, Stable Diffusion 1.5 inpainting, about 2 GB in fp16, fits a 4 GB
  card). Only the area around the mask is cut out, enlarged, filled in and pasted back with
  soft edges, so the rest of the photo (a face, the room) stays exactly as it was. Until
  that model is downloaded, the generation model's weights fill in instead (rougher).
- Models with a safety checker black out a result it flags; that is reported as such, not
  mistaken for the fp16 fault below.

Half precision (fp16) halves memory, but some cards (the GTX 16 series above all) compute
it wrongly and every picture comes out black. On GTX 16 cards cuDNN's benchmark mode is
switched on, which picks kernels that do fp16 right on them, and the picture decoder (VAE)
runs in fp32 inside the fp16 model, since its overflow is what most often blacks a picture
out; a black result is still
retried in full precision (fp32), and that choice is kept in backend/.local-ai.json.
Cards under 6 GB (and fp32 on cards under 12 GB) use sd-turbo, which is small enough to
sit entirely on a 4 GB card in fp16. A picture that is still black is reported as an
error, never returned as a result.

The image models understand English only. A Turkish prompt is first translated on this
computer (LOCAL_TRANSLATE_MODEL, Helsinki-NLP/opus-mt-tr-en, about 300 MB, on the processor,
licence CC BY 4.0); without that model the prompt goes as it is.

Only one image model is held in memory at a time (generation and masked edits share one): in
fp32 each takes several GB, and two at once can fill an 8 GB computer until it freezes.

The packages (torch, diffusers, ...) are optional: without them `available()` is False and
the backend reports that instead of failing at import.
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from typing import Any

from PIL import Image, ImageChops, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(HERE, ".local-ai.json")


class _HardwareLock:
    """One AI request across threads and processes, so two workers cannot fill an 8 GB PC.

    The operating system releases the file lock if a worker crashes. The lock is reentrant:
    a worker request and local_ai.generate/edit can both hold it without deadlocking.
    """

    def __init__(self) -> None:
        self._thread = threading.RLock()
        self._depth = 0
        self._file: Any = None

    def __enter__(self) -> "_HardwareLock":
        self._thread.acquire()
        if self._depth == 0:
            try:
                path = os.path.join(tempfile.gettempdir(), "meme-atolyesi-local-ai.lock")
                self._file = open(path, "a+b")
                if os.name == "nt":
                    import msvcrt

                    self._file.seek(0, os.SEEK_END)
                    if self._file.tell() == 0:
                        self._file.write(b"\0")
                        self._file.flush()
                    self._file.seek(0)
                    try:  # LK_LOCK tries for about 10 seconds, then gives up
                        msvcrt.locking(self._file.fileno(), msvcrt.LK_LOCK, 1)
                    except OSError as e:
                        raise RuntimeError("başka bir yapay zekâ işi sürüyor (kurulum ya da başka bir pencere); "
                                           "o bitince yeniden dene (another AI job holds the lock)") from e
                else:
                    import fcntl

                    fcntl.flock(self._file.fileno(), fcntl.LOCK_EX)
            except Exception:
                if self._file is not None:
                    self._file.close()
                    self._file = None
                self._thread.release()
                raise
        self._depth += 1
        return self

    def __exit__(self, *_args: Any) -> None:
        self._depth -= 1
        try:
            if self._depth == 0 and self._file is not None:
                try:
                    if os.name == "nt":
                        import msvcrt

                        self._file.seek(0)
                        msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
                finally:
                    self._file.close()
                    self._file = None
        finally:
            self._thread.release()


_lock = _HardwareLock()
_pipes: dict[str, Any] = {}
# A pipeline whose model a ControlNet pipeline streams through a small card (_with_control):
# no longer in _pipes, but still the way to that model while that ControlNet pipeline is.
_carried: dict[str, Any] = {}


_device: str | None = None
_inpaint_missing = False
_controls_missing: set[str] = set()
_face_id_missing = False
# The largest side a fill is drawn at after the graphics card ran out of memory (see
# _checked): kept until the app restarts, so the next pictures don't run out again. None: no cap.
_side_cap: int | None = None
side_override: int | None = None  # set by training (tuning.applied): its tries drawn this small
OOM_SIDES = (512, 384)  # tried in turn after running out of memory, each smaller than before
# How tightly the models sit on the card (see _place), raised by _make after running out of
# memory before any picture is drawn smaller: 1 only the running part on the card, 2 streamed
# piece by piece. Kept until the app restarts, like _side_cap.
_tight = 0
TIGHT_STEPS = 2
# The inpainting model's safety checker, run by _flagged instead of by the pipeline, which
# would black the picture out before it can be looked at.
_checker: tuple[Any, Any] | None = None  # the line-keeping ControlNet could not be had this run
# Set by the worker to report progress: on_step(step, steps) and on_stage("load", model).
on_step: Any = None
on_stage: Any = None


# Keeping the computer usable while a picture is drawn (gentle): the model process runs at a
# lower priority (local_client.py) on all but one processor core, and on a small graphics
# card it pauses this long after each step, so Windows gets the card to draw the screen
# (a card busy without a break makes the desktop and the browser stutter).
STEP_PAUSE = 0.03
# Clean up before Windows starts thrashing. The old 1.5 GB threshold was reached only after
# the desktop had already become unresponsive on the 8 GB GTX 1650 machine.
LOW_RAM_GB = 2.5
START_RAM_GB = 1.5


def cores() -> int:
    """At most four workers: the i5-10300H has four physical cores; leave logical cores free."""
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def gentle() -> None:
    """Called once by the model process: a lower priority and one core left free."""
    try:
        if os.name != "nt":
            os.nice(5)  # on Windows the process is started at a lower priority (local_client)
    except (AttributeError, OSError):
        pass
    try:
        import torch

        torch.set_num_threads(cores())
    except Exception:  # no torch: nothing to hold back
        pass


def _unload_helpers() -> None:
    """Release auxiliary models already imported, without importing anything new."""
    for name in ("faceswap", "erase", "meaning", "upscale"):
        module = sys.modules.get(name)
        release = getattr(module, "unload", None)
        if callable(release):
            try:
                release()
            except Exception:
                pass


def commit_room_gb() -> float | None:
    """What Windows can still promise programs, in GB: the commit left and what the page file
    can grow by on the system disk. A small number alone is no trouble while the disk has
    room. None on other systems, or when it cannot be read."""
    left = free_commit_gb()
    if left is None:
        return None
    try:
        return left + shutil.disk_usage(os.environ.get("SystemDrive", "C:") + os.sep).free / 1024**3
    except OSError:
        return None


def before_request() -> None:
    """Make room before loading a model, rather than after the computer starts thrashing."""
    free, room = free_ram_gb(), commit_room_gb()
    if 0 < free < LOW_RAM_GB or (room is not None and room < LOW_RAM_GB):
        _note(f"only {free:.1f} GB free before the request{'' if room is None else f' ({room:.1f} GB with the page file)'}: "
              "releasing cached models")
        unload()
        _unload_helpers()
        gc.collect()
        free, room = free_ram_gb(), commit_room_gb()
    if room is not None and room < START_RAM_GB:
        raise RuntimeError(
            f"Windows'un sanal belleği ve sistem diski dolu (yalnızca {room:.1f} GB kaldı); diskte yer aç, "
            "diğer programları kapat ve yeniden dene (not enough page file and disk to start safely)"
        )
    if 0 < free < START_RAM_GB:
        raise RuntimeError(
            f"başlamadan önce yalnızca {free:.1f} GB RAM boşta; tarayıcı ve oyunları kapatıp yeniden dene "
            "(not enough free memory to start safely)"
        )


def after_request() -> bool:
    """Release everything at low memory; True asks the worker to exit and free CUDA/PyTorch too."""
    global _translator
    free = free_ram_gb()
    if not (0 < free < LOW_RAM_GB):
        return False
    _note(f"only {free:.1f} GB free memory ({memory()}): letting the models go until the next request")
    unload()
    _unload_helpers()
    _translator = None
    gc.collect()
    return True


def _pause() -> float:
    return STEP_PAUSE if device() == "cuda" and gpu()[1] < 6 else 0.0


def _progress(pipe: Any) -> dict[str, Any]:
    """Pipeline arguments that report each finished step to on_step, and pause after it on a
    small card (STEP_PAUSE)."""
    pause = _pause()
    if on_step is None and not pause:
        return {}

    def step_end(p: Any, i: int, _t: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        try:
            if on_step is not None:
                on_step(i + 1, int(getattr(p, "num_timesteps", 0) or 0))
        except Exception:
            pass  # progress is a nicety; never let it stop a picture
        if pause:
            import torch

            torch.cuda.synchronize()  # the step really done, then the card is free for a moment
            time.sleep(pause)
        return kwargs

    return {"callback_on_step_end": step_end}


def available() -> bool:
    """Whether the packages are installed (without importing them: torch takes seconds)."""
    importlib.invalidate_caches()  # setup may have installed them while the app runs
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers", "transformers", "accelerate"))


def device() -> str:
    global _device
    if _device is None:
        import torch

        if torch.cuda.is_available():
            _device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            _device = "mps"
        else:
            _device = "cpu"
    return _device


def prepare() -> None:
    """Imports torch and finds the device in the background, so /api/health stays quick."""
    if available():
        threading.Thread(target=device, daemon=True).start()


# What the precision guards noted while the current picture was made, for its error.
_precision_notes: list[str] = []


def _note(line: str) -> None:
    if "NaN" in line or "fp32" in line:
        _precision_notes.append(line)
        del _precision_notes[:-6]
    try:
        with open(os.path.join(HERE, "launch.log"), "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + "local AI: " + line + "\n")
    except OSError:
        pass


def _state() -> dict[str, Any]:
    try:
        with open(STATE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


# How long a picture takes against how good it is, chosen in the app (Hız ayarı) and kept in
# STATE, so the worker process reads it too. steps: the model's steps (20 is the balanced
# default); side: the size an area is drawn at (None: what the card manages); refine: the
# last light pass; lines: following the person's lines (ControlNet).
SPEEDS: dict[str, dict[str, Any]] = {
    # Drawn small and few steps, then enlarged by the super-resolution network (_enlarge):
    # like a game drawing at a low resolution and letting a network fill in the pixels.
    "superfast": {"steps": 0.5, "side": 384, "refine": False, "lines": False, "tries": 1},
    "fast": {"steps": 0.6, "side": 512, "refine": False, "lines": False, "tries": 1},
    "balanced": {"steps": 1.0, "side": None, "refine": True, "lines": True, "tries": 2},
    "quality": {"steps": 1.5, "side": None, "refine": True, "lines": True, "tries": 3},
}


# Set by training (tuning.applied) to try at the fast speed whatever the app's choice.
speed_override: str | None = None


def speed() -> str:
    """The speed chosen in the app: "fast", "balanced" (the default) or "quality"."""
    if speed_override in SPEEDS:
        return speed_override
    name = _state().get("speed")
    return name if name in SPEEDS else "balanced"


def set_speed(name: str) -> None:
    if name not in SPEEDS:
        raise ValueError("speed must be superfast, fast, balanced or quality")
    data = _state()
    data["speed"] = name
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(data, f)
    _note(f"speed: {name}")


def _speed_steps(steps: int) -> int:
    """steps for the chosen speed (at least 4)."""
    return max(4, round(steps * SPEEDS[speed()]["steps"]))


def gpu() -> tuple[str, float]:
    """The graphics card's name and memory in GB, or ('', 0) without CUDA."""
    if device() != "cuda":
        return "", 0.0
    import torch

    props = torch.cuda.get_device_properties(0)
    return props.name, props.total_memory / 1024**3


def full_precision() -> bool:
    """fp32 instead of fp16: on the processor, after a black picture in fp16, or when asked
    (LOCAL_FP32=1 in .env: to see whether a fault that is not a whole black picture, a dark
    patch or band, comes from the card's half-precision maths; slower, needs more memory)."""
    if device() == "cpu" or os.getenv("LOCAL_FP32", "").strip() == "1":
        return True
    # Remembered after a black picture, but only where the memory allows it: an earlier version
    # switched 8 GB computers to fp32 for good, and they then froze on every picture.
    return bool(_state().get("fp32")) and fp32_affordable()


# fp32 doubles the models in memory; with less than this the computer runs out and freezes.
FP32_RAM_GB = 12.0


def fp32_affordable() -> bool:
    """Whether this computer has the memory to switch to fp32 by itself: memory that cannot be read
    (0) is not taken for enough. LOCAL_FP32=1 still switches to it."""
    return total_ram_gb() >= FP32_RAM_GB


def needs_cudnn_benchmark(name: str) -> bool:
    """GTX 16 cards give NaN (black pictures) in fp16 unless cuDNN benchmarks its kernels."""
    return "GTX 16" in name.upper()


def remember_full_precision(reason: str) -> None:
    data = _state()
    data.update(fp32=True, reason=reason, gpu=gpu()[0])
    try:
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except OSError:
        pass
    _note(f"switching to full precision (fp32): {reason}")


def gen_model() -> str:
    override = os.environ.get("LOCAL_GEN_MODEL", "").strip()
    if override:
        return override
    mem = gpu()[1]
    if device() == "cpu" or mem < 6 or (full_precision() and mem < 12):
        return "stabilityai/sd-turbo"
    return "stabilityai/sdxl-turbo"


def edit_model() -> str:
    return os.environ.get("LOCAL_EDIT_MODEL", "").strip() or "timbrooks/instruct-pix2pix"


# The original repository was withdrawn; these hold the same model.
# Best first. Absolute Reality and Realistic Vision are Stable Diffusion 1.5 inpainting models
# trained further on photographs (skin, muscles, light); the plain one is the fallback. All are
# about 2 GB in fp16 and fit a 4 GB card. Licence: CreativeML OpenRAIL-M.
INPAINT_MODELS = (
    "Lykon/absolute-reality-1.6525-inpainting",
    "Uminosachi/realisticVisionV51_v51VAE-inpainting",
    "sd-legacy/stable-diffusion-inpainting",
    "stable-diffusion-v1-5/stable-diffusion-inpainting",
)
NEGATIVE = (
    "blurry, deformed, bad anatomy, extra limbs, extra fingers, distorted face, low quality, watermark, "
    "cartoon, painting, 3d render, nsfw, nude, shirtless, bare chest, naked torso, tattoo, tattoos, "
    "body paint, text, letters, logo"
)


# Keeps the lines of the person while they are repainted (the pose, the hands, a t-shirt's
# print): ControlNet 1.1 Canny by lllyasviel, about 0.7 GB in fp16. Licence: CreativeML OpenRAIL-M.
# The lines come from the photo itself (OpenCV's Canny), so no other model is needed.
CONTROLNET_MODEL = "lllyasviel/control_v11p_sd15_canny"
LINES_SCALE = 0.6  # how strictly the lines are followed
LINES_END = 0.7  # followed for the first 70% of the steps; the rest is left to the model


def controlnet_model() -> str:
    return os.environ.get("LOCAL_CONTROLNET_MODEL", "").strip() or CONTROLNET_MODEL


def inpaint_models() -> tuple[str, ...]:
    override = os.environ.get("LOCAL_INPAINT_MODEL", "").strip()
    return (override,) if override else INPAINT_MODELS


# How many more times a fill the safety checker hid is drawn, and what those tries add.
BLOCKED_RETRIES = 2
# The last touch over a fill (see _refine): how much it may change, and what it asks for.
REFINE_STRENGTH = 0.3
REFINE = ", high quality photo, natural skin texture, correct anatomy, natural proportions"
DRESSED = ", fully clothed"  # no garment named: a wizard keeps his robe


# Requests for nudity are refused outright (Turkish, folded to plain letters, and English).
NUDITY = re.compile(
    r"(^|[^a-z])(nude|naked|nudity|topless|bottomless|nsfw|lingerie|underwear|bikini|explicit|sexy|erotic|porn"
    r"|ciplak|soy\b|soyun|ic camasir|mayo\b|seksi|erotik|porno)"
)
# A flagged fill is still shown when it bares about as much skin as the photo did: at most
# this many face-sized areas more (bigger arms are one or two; a bare torso is four or more).
SKIN_FACES = 2.0


def _fold(text: str) -> str:
    return text.lower().translate(str.maketrans("çğıöşüâîû", "cgiosuaiu")).replace("i̇", "i")


class Blocked(RuntimeError):
    """The model's safety checker hid the result."""


def describe() -> dict[str, Any]:
    """What /api/health shows about the local models."""
    if not available():
        return {"ready": False, "device": None, "model": None}
    # Until prepare() has finished, the device (and so the default model) is not known yet.
    model = os.environ.get("LOCAL_GEN_MODEL", "").strip() or (gen_model() if _device else None)
    info: dict[str, Any] = {"ready": True, "device": _device, "model": model}
    if _device == "cuda":
        name, mem = gpu()
        info.update(gpu=name, gpu_memory_gb=round(mem, 1), precision="fp32" if full_precision() else "fp16")
    return info


TURKISH_LETTERS = set("çğıöşüÇĞİÖŞÜ")
# Common Turkish words that are written without Turkish letters.
TURKISH_WORDS = {
    "bir", "ve", "ile", "gibi", "bu", "su", "olan", "icin", "yap", "ekle", "kedi", "kopek",
    "adam", "kadin", "cocuk", "arka", "plan", "renkli", "komik", "uzay", "deniz", "araba",
    "ev", "orman", "sapka", "takim", "elbise", "gece", "sabah", "yaz", "kis", "kirmizi",
    "mavi", "yesil", "sari", "siyah", "beyaz", "buyuk", "kucuk", "giymis", "takmis", "olsun",
    "yapar", "mi", "mu", "da", "de", "ama", "cok", "en", "daha", "resmi", "fotograf",
}
_translator: tuple[Any, Any] | None = None
_translations: dict[str, str] = {}  # small text-only cache; survives when the model is unloaded


def looks_turkish(text: str) -> bool:
    if any(c in TURKISH_LETTERS for c in text):
        return True
    words = {w.strip(".,!?;:'\"()").lower() for w in text.split()}
    return len(words & TURKISH_WORDS) >= 1


def translate_model() -> str:
    return os.environ.get("LOCAL_TRANSLATE_MODEL", "").strip() or "Helsinki-NLP/opus-mt-tr-en"


def _load_translator() -> tuple[Any, Any]:
    global _translator
    if _translator is None:
        from transformers import MarianMTModel, MarianTokenizer

        name = translate_model()
        last: Exception | None = None
        for local_only in (True, False):
            try:
                tok = MarianTokenizer.from_pretrained(name, local_files_only=local_only)
                model = MarianMTModel.from_pretrained(name, local_files_only=local_only)
                break
            except Exception as e:  # not cached yet, or no internet
                last = e
        else:
            raise RuntimeError(f"translation model {name} could not be loaded: {last}")
        model.eval()  # small: stays on the processor, the card keeps its memory for images
        _translator = (tok, model)
        _note(f"loaded translation model {name}")
    return _translator


def english(prompt: str) -> str:
    """The prompt in English for the image models: Turkish is translated, anything else and
    any failure leave it as it is."""
    if not looks_turkish(prompt):
        return prompt
    cached = _translations.get(prompt)
    if cached is not None:
        return cached
    parts = [p.strip() for p in prompt.split(",") if p.strip()]
    turkish = [looks_turkish(p) for p in parts]
    # An English description with Turkish words added ("a wizard..., gözlüklü"): only the
    # Turkish parts are translated, so the English stays as written.
    pieces = parts if not all(turkish) else [prompt]
    to_translate = [p for p, t in zip(parts, turkish) if t] if not all(turkish) else [prompt]
    try:
        import torch

        tok, model = _load_translator()
        with torch.no_grad():
            batch = tok(to_translate, return_tensors="pt", padding=True, truncation=True, max_length=256)
            out = model.generate(**batch, max_new_tokens=128, num_beams=4)
        done = iter(tok.decode(o, skip_special_tokens=True).strip() for o in out)
    except Exception as e:
        _note(f"translation failed, prompt used as written: {type(e).__name__}: {e}")
        return prompt
    if all(turkish):
        got = [next(done, "")]
        text = got[0]
    else:
        got = [next(done, "") if t else p for p, t in zip(pieces, turkish)]
        text = ", ".join(g or p for g, p in zip(got, pieces))
    if not all(got):  # nothing came back for a part: tried again next time, not remembered
        _note("translation came back empty, the prompt (or that part) used as written")
        return text or prompt
    # The words stay out of launch.log (they are the user's): only how long they were.
    _note(f"translated a prompt of {len(prompt)} characters into {len(text)}")
    _translations[prompt] = text
    if len(_translations) > 128:  # bounded: repeated commands stay instant without unbounded growth
        _translations.pop(next(iter(_translations)))
    return _translations[prompt]


_card: tuple[str, float] | None = None  # the card as its driver names it, asked once (describe_without_torch)


def describe_without_torch() -> dict[str, Any]:
    """describe() for the app process, which leaves torch to the worker: the card from its
    driver (nvidia-smi), the device and model the worker will use on it, as gen_model picks."""
    global _card
    if not available():
        return {"ready": False, "device": None, "model": None}
    if _card is None:
        import disk

        name = disk.card_name()
        _card = (name, disk.card_memory_gb() if name else 0.0)
    name, mem = _card
    # As full_precision, without device(): that would load torch into this process.
    fp32 = os.getenv("LOCAL_FP32", "").strip() == "1" or (bool(_state().get("fp32")) and fp32_affordable())
    device_name = _device or ("cuda" if name else "cpu")
    model = os.environ.get("LOCAL_GEN_MODEL", "").strip() or (
        "stabilityai/sd-turbo" if device_name == "cpu" or mem < 6 or (fp32 and mem < 12) else "stabilityai/sdxl-turbo")
    return {"ready": True, "device": device_name, "model": model,
            "card": f"{name} ({mem:.1f} GB)" if name else None, "card_gb": mem}


def _is_turbo(model: str) -> bool:
    return "turbo" in model.lower()


def _load(kind: str, model: str, loader: Any, download: bool = True) -> Any:
    """A pipeline, loaded once; from the cache when it is there, else downloaded (unless
    download is False)."""
    key = f"{kind}:{model}"
    if key in _pipes:
        return _pipes[key]
    # One model in memory: drop the other one before loading this.
    if _pipes:
        unload()
    _note(f"loading {model} (RAM {total_ram_gb():.1f} GB, {memory()})")
    if on_stage is not None:
        on_stage("load", model)
    import torch

    dev = device()
    fp32 = full_precision()
    dtype = torch.float32 if fp32 else torch.float16
    if dev == "cuda":
        cap_card_memory()
    if dev == "cuda" and needs_cudnn_benchmark(gpu()[0]):
        torch.backends.cudnn.benchmark = True
        if not fp32:
            attention_in_full_precision()
            if _state().get("cudnn_off"):
                torch.backends.cudnn.enabled = False
    with _spent("model_load"):
        pipe = _from_pretrained(loader, model, dtype, dev, download)
    if kind == "inpaint":
        # DPM++ 2M Karras: as good in 20 steps as the default sampler in 30 or more.
        from diffusers import DPMSolverMultistepScheduler

        # Named outright: some models' own settings name another sampler (DEIS), which this one
        # refuses, and the model would not load at all.
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True,
                                                                 algorithm_type="dpmsolver++")
    _place(pipe, dev, fp32)
    if kind == "inpaint":
        _hold_checker(pipe)
    pipe.set_progress_bar_config(disable=True)
    _pipes[key] = pipe
    name, mem = gpu()
    _note(f"loaded {model} on {dev} {name} ({mem:.1f} GB) in {'fp32' if fp32 else 'fp16'}, RAM {total_ram_gb():.1f} GB")
    return pipe


def _from_pretrained(loader: Any, model: str, dtype: Any, dev: str, download: bool) -> Any:
    errors: list[str] = []
    # The cache first, so no internet is needed once the model is here. The fp16 files are
    # half the download and also serve fp32 (they are widened on loading), but not every
    # model has them.
    for local_only in (True, False) if download else (True,):
        for variant in (("fp16", None) if dev in ("cuda", "mps") else (None,)):
            try:
                return loader.from_pretrained(model, dtype=dtype, variant=variant, local_files_only=local_only,
                                              low_cpu_mem_usage=True)
            except Exception as e:  # not cached, or no such variant
                errors.append(f"{type(e).__name__}: {e}")
    raise RuntimeError(f"model {model} could not be loaded: {errors[-1] if errors else 'unknown error'}")


def _with_lines(pipe: Any) -> Any | None:
    """The fill-in pipeline with the line-keeping ControlNet added (sharing the loaded
    model), or None when the ControlNet can't be had (then the fill runs without it)."""
    return _with_control(pipe, controlnet_model())


def _with_pose(pipe: Any) -> Any | None:
    """The fill-in pipeline with the pose ControlNet (POSE_MODEL), or None."""
    return _with_control(pipe, POSE_MODEL)


def _with_control(pipe: Any, model: str) -> Any | None:
    key = f"lines:{model}"
    if key in _pipes:
        return _pipes[key]
    if model in _controls_missing:
        return None
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetInpaintPipeline

    # One ControlNet at a time: two do not fit a 4 GB card beside the model.
    for other in [k for k in _pipes if k.startswith("lines:")]:
        del _pipes[other]
    dev, fp32 = device(), full_precision()
    dtype = torch.float32 if fp32 else torch.float16
    if on_stage is not None:
        on_stage("load", model)
    try:
        with _spent("controlnet_load"):
            net = _from_pretrained(ControlNetModel, model, dtype, dev, download=True)
    except Exception as e:  # no internet the first time: fill without it, try again next start
        _controls_missing.add(model)
        _note(f"ControlNet {model} not available, filling without it: {e}")
        return None
    lines = StableDiffusionControlNetInpaintPipeline.from_pipe(pipe, controlnet=net)
    unet_device = getattr(getattr(pipe, "unet", None), "device", None)
    if getattr(unet_device, "type", "cpu") == dev and gpu()[1] >= 6:
        net.to(dev)  # enough room for the base model and ControlNet on a larger card
    else:
        # Never add ControlNet to a model already filling a small card. Stream both through
        # the GPU instead; this avoids the 3+ GB VRAM peaks seen on the 4 GB GTX 1650.
        for k in [k for k, v in _pipes.items() if v is pipe]:
            # Kept within reach: dropped, the next fill loaded the model again from the disk,
            # and the ControlNet after it (a user's log: about a minute and a half per try).
            _carried[k] = pipe
            del _pipes[k]
        remove = getattr(pipe, "remove_all_hooks", None)
        if callable(remove):
            remove()
        if getattr(unet_device, "type", "cpu") == dev:
            lines.to("cpu")
        _place(lines, dev, fp32)
    lines.set_progress_bar_config(disable=True)
    _pipes[key] = lines
    _note(f"loaded {model}")
    return lines


# What the ControlNet follows (see lines_image): "person" for a new costume or scene (the room
# may change), "photo" for a look (the room's lines are kept too, so nothing is invented in it).
# "figure" for a character: the person's outline is followed as well (see FIGURE_SCALE).
LINE_MODES = ("person", "photo", "figure")
FIGURE_SCALE = 0.9  # the outline followed firmly: a whole new costume and scene around it
FIGURE_END = 0.85
FIGURE_SMALL_FACE = 0.12  # a face lower than this part of the picture: a whole-body photo
FIGURE_WORDS = ", full body shot, the whole person standing in view, same pose"


def lines_image(crop: Image.Image, person: Image.Image | None, w: int, h: int, mode: str = "person") -> Image.Image | None:
    """The lines (edges) of `crop`, at w x h, for the ControlNet. Never near the person's
    outline, so arms and shoulders may grow; with mode "person" only inside the person (the
    room may change), with "photo" the room's lines too. None when there is no person."""
    import cv2
    import numpy as np

    if person is None:
        return None
    whole = (np.asarray(person.resize((w, h), Image.NEAREST)) > 0).astype(np.uint8)
    r = max(4, round(max(w, h) * 0.04))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    inside = cv2.erode(whole, disc) > 0
    if inside.sum() < w * h * 0.02:
        return None
    keep = inside | ~(cv2.dilate(whole, disc) > 0) if mode == "photo" else inside
    gray = np.asarray(crop.convert("L").resize((w, h), Image.LANCZOS))
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 80, 160)
    edges[~keep] = 0
    if mode == "figure":
        # The person's outline too, a little outside it (a costume may be a little wider):
        # it holds the figure's size, place and pose, so the model does not draw a new,
        # bigger person around the kept face.
        grown = cv2.dilate(whole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r + 1, r + 1)))
        edges |= cv2.morphologyEx(grown * 255, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return Image.fromarray(edges).convert("RGB")


def _person(rgb: Image.Image) -> Image.Image | None:
    try:
        import faces

        if faces.available():
            return faces.person_mask(rgb)
    except Exception as e:
        _note(f"person not found for the lines: {e}")
    return None


def _model_gb(pipe: Any) -> float:
    total = 0
    for part in getattr(pipe, "components", {}).values():
        params = getattr(part, "parameters", None)
        if callable(params):
            total += sum(p.numel() * p.element_size() for p in params())
    return total / 1024**3


def _place(pipe: Any, dev: str, fp32: bool) -> None:
    if dev == "cuda":
        mem = gpu()[1]
        _ease(pipe)
        if not fp32:
            vae_in_full_precision(pipe)
        if _tight >= 2:
            # Ran out of memory with only the running part on the card: stream it piece by
            # piece (slower, same picture).
            pipe.enable_sequential_cpu_offload()
            return
        if _tight >= 1:
            pipe.enable_model_cpu_offload()
            return
        if _model_gb(pipe) < mem * 0.7:
            # It fits on the card with room to work: move it there whole, which also frees
            # the computer's memory.
            pipe.to(dev)
            return
        if fp32 and mem < 6:
            # A small card in fp32: stream the model through the card piece by piece.
            pipe.enable_sequential_cpu_offload()
            return
        if mem < 12:
            # Laptop cards often have 4-8 GB: keep only the running part of the model on the card.
            pipe.enable_model_cpu_offload()
            return
    pipe.to(dev)


def attention_in_full_precision() -> bool:
    """Attention worked out in fp32 inside the fp16 model, for GTX 16 cards.

    On these cards the model's attention overflows in fp16 (a user's log: NaN in the picture
    with the decoder already in fp32, then a black result). Every attention in diffusers, the
    face identity adapter's and the ControlNets' included, calls
    torch.nn.functional.scaled_dot_product_attention, so that one function is wrapped: fp16
    inputs are widened, the answer narrowed back. It costs a few tens of MB on the card and
    some speed, not the several GB of a whole model in fp32. True when it was wrapped now."""
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError:
        return False

    sdpa = getattr(functional, "scaled_dot_product_attention", None)
    if sdpa is None or getattr(sdpa, "_full_precision", False):
        return False

    names = ("attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa")

    def wide_sdpa(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
        if query.dtype != torch.float16:
            return sdpa(query, key, value, *args, **kwargs)
        kwargs.update(zip(names, args))
        mask = kwargs.get("attn_mask")
        if isinstance(mask, torch.Tensor) and mask.dtype == torch.float16:
            mask = kwargs["attn_mask"] = mask.float()
        key, value = key.float(), value.float()
        rows = query.shape[-2]
        step = attention_rows(query.shape, key.shape[-2])
        if kwargs.get("is_causal") or rows <= step:
            return sdpa(query.float(), key, value, **kwargs).to(torch.float16)
        # In pieces of query rows: the fp32 attention scores of a whole 512 px picture are
        # larger than a 4 GB card, and the excess spilled into the computer's memory (a
        # user's log: peak 6.0 GB on a 4.0 GB card, half an hour for one swap). Each query
        # row's answer depends only on that row, so the result is the same.
        cut = isinstance(mask, torch.Tensor) and mask.dim() >= 2 and mask.shape[-2] == rows
        parts = []
        for start in range(0, rows, step):
            piece = dict(kwargs)
            if cut:
                piece["attn_mask"] = mask[..., start:start + step, :]
            parts.append(sdpa(query[..., start:start + step, :].float(), key, value, **piece).to(torch.float16))
        return torch.cat(parts, dim=-2)

    wide_sdpa._full_precision = True  # type: ignore[attr-defined]
    functional.scaled_dot_product_attention = wide_sdpa
    # Matrix products in fp16 also add up in fp32, not in fp16, on these cards.
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    _note("attention in fp32 inside the fp16 model (GTX 16 card)")
    return True


# The most card memory the fp32 attention scores of one piece of query rows may take.
ATTENTION_CHUNK_MB = 256


def attention_rows(query_shape: Any, key_rows: int) -> int:
    """How many query rows one piece of the fp32 attention takes (at least one)."""
    heads = 1
    for n in tuple(query_shape)[:-2]:
        heads *= int(n)
    return max(1, int(ATTENTION_CHUNK_MB * 2**20 // (4 * max(1, int(key_rows)) * max(1, heads))))


# The share of the card the models may take. Past it PyTorch reports "out of memory", which
# _make answers by streaming the model more and drawing smaller, instead of Windows quietly
# moving the excess into the computer's memory, which made one swap take half an hour.
# LOCAL_CARD_CAP=0 in backend/.env turns it off.
CARD_SHARE = 0.9
_card_capped = False


def cap_card_memory() -> bool:
    """Caps this process at CARD_SHARE of the graphics card, once. True when it was set now."""
    global _card_capped
    if _card_capped or os.environ.get("LOCAL_CARD_CAP", "1").strip() == "0":
        return False
    try:
        import torch

        torch.cuda.set_per_process_memory_fraction(CARD_SHARE)
    except Exception as e:  # no card, or an old PyTorch: run as before
        _note(f"graphics card memory not capped: {e}")
        return False
    _card_capped = True
    _note(f"graphics card memory capped at {CARD_SHARE:.0%}; past it the model is streamed more or drawn smaller")
    return True


def vae_in_full_precision(pipe: Any) -> bool:
    """The picture decoder (VAE) in fp32 while the rest of the model stays in fp16.

    In fp16 the decoder's numbers can overflow into NaN, and the whole picture comes out black;
    GTX 16 cards hit this often. In fp32 it takes about 170 MB more on the card, not the
    several GB a whole model in fp32 takes. Its inputs are widened on the way in and the
    encoder's latents narrowed on the way out, so the fp16 model around it sees no change.
    The pipelines made from this one with from_pipe share the same decoder, so they get it
    too. True when the decoder was changed."""
    vae = getattr(pipe, "vae", None)
    if vae is None or type(vae).__name__ != "AutoencoderKL" or getattr(vae, "_full_precision", False):
        return False
    import torch

    half = next(vae.parameters()).dtype
    if half == torch.float32:
        return False
    vae.to(dtype=torch.float32)
    decode, encode = vae.decode, vae.encode

    def wide_decode(z: Any, *args: Any, **kwargs: Any) -> Any:
        # Where a NaN starts, for the log: already in what the model made, or in the decoding.
        if not torch.isfinite(z).all():
            _note("NaN in the model's latents before decoding: the model (not the decoder) went wrong in fp16")
        with cudnn_on():
            out = decode(z.to(torch.float32), *args, **kwargs)
        sample = out[0] if isinstance(out, tuple) else getattr(out, "sample", None)
        if isinstance(sample, torch.Tensor) and torch.isfinite(z).all() and not torch.isfinite(sample).all():
            _note("NaN made by the decoder from finite latents")
        return out

    def narrow(dist: Any) -> None:
        for name in ("parameters", "mean", "logvar", "std", "var"):
            value = getattr(dist, name, None)
            if isinstance(value, torch.Tensor):
                setattr(dist, name, value.to(half))

    def wide_encode(x: Any, *args: Any, **kwargs: Any) -> Any:
        with cudnn_on():
            out = encode(x.to(torch.float32), *args, **kwargs)
        narrow(out[0] if isinstance(out, tuple) else out.latent_dist)
        return out

    vae.decode, vae.encode = wide_decode, wide_encode
    vae._full_precision = True
    _note("picture decoder (VAE) in fp32, the rest of the model in fp16")
    return True


@contextlib.contextmanager
def cudnn_on() -> Iterator[None]:
    """cuDNN on for a part that runs in fp32 (the picture decoder), also where it was turned
    off for the fp16 model (cudnn_off_for_fp16): its NaN is in fp16 kernels only. Without
    cuDNN, PyTorch's own convolution unfolds the picture into a buffer first, about 1.8 GB in
    the decoder's last layers at 640 px: on a 4 GB card that spilled into the computer's
    memory, the computer froze and Windows reset the card (a user's report)."""
    import torch

    cudnn = torch.backends.cudnn
    was = cudnn.enabled
    cudnn.enabled = True
    try:
        yield
    finally:
        cudnn.enabled = was


def _ease(pipe: Any) -> None:
    """Small cards: decode in pieces (VAE slicing), so the card does not run short of memory
    at the end of a picture. Not VAE tiling: pictures here are at most about 768 px, which
    decode whole, and tiles can leave faint seams."""
    if device() != "cuda" or gpu()[1] >= 6:
        return
    # Attention in pieces only without PyTorch's own memory-saving attention (SDPA, PyTorch 2):
    # with it, slicing only slows the model down, and it clashes with the face identity
    # adapter's attention (a slice_size error in a user's log, after which faces were not drawn again).
    # Only when some attention is in pieces: turning slicing off puts plain attention in every
    # place, also over the face identity adapter's while it is loaded, and the model then fails
    # with "'tuple' object has no attribute 'shape'" (a user's log: the pose ControlNet loaded
    # for a head being drawn again, on a 4 GB card).
    disable = getattr(pipe, "disable_attention_slicing", None)
    if callable(disable) and _sliced(pipe):
        try:
            disable()
        except Exception as e:
            _note(f"disable_attention_slicing not available: {e}")
    eases = ["enable_vae_slicing"]
    try:
        import torch.nn.functional as functional

        if not hasattr(functional, "scaled_dot_product_attention"):
            eases.insert(0, "enable_attention_slicing")
    except ImportError:
        pass
    for ease in eases:
        fn = getattr(pipe, ease, None)
        if callable(fn):
            try:
                fn()
            except Exception as e:  # not every pipeline has every part
                _note(f"{ease} not available: {e}")


def _sliced(pipe: Any) -> bool:
    """Some of the model's attention is worked out in pieces (attention slicing); True when
    that can't be told."""
    procs = getattr(getattr(pipe, "unet", None), "attn_processors", None)
    if not isinstance(procs, dict):
        return True
    return any("Sliced" in type(p).__name__ for p in procs.values())


def _text2img() -> Any:
    from diffusers import AutoPipelineForText2Image

    return _load("text2img", gen_model(), AutoPipelineForText2Image)


def _inpaint() -> tuple[Any, bool]:
    """The fill-in pipeline and whether it is the dedicated inpainting model."""
    from diffusers import AutoPipelineForInpainting

    for model in inpaint_models():
        if f"inpaint:{model}" in _pipes:
            return _pipes[f"inpaint:{model}"], True
    carried = _carried_pipe("inpaint:")
    if carried is not None:
        return carried, True
    global _inpaint_missing
    errors = []
    # What is already on this computer first, best first: a request never waits for a
    # download while an older model is here (the setup downloads the best one).
    for download in (False, True):
        for model in () if _inpaint_missing else inpaint_models():
            try:
                return _load("inpaint", model, AutoPipelineForInpainting, download=download), True
            except Exception as e:  # not downloaded yet and no internet, or the repository moved
                errors.append(f"{model}: {e}")
    if not _inpaint_missing:
        # Not again until the app restarts: each try can wait on the network.
        _inpaint_missing = True
        _note(f"inpainting model not available, filling in with {gen_model()}: {errors[-1] if errors else ''}")
    return _shared_inpaint(), False


def _carried_pipe(prefix: str) -> Any | None:
    """The model a ControlNet pipeline in _pipes streams (see _carried), or None."""
    if not any(k.startswith("lines:") for k in _pipes):
        _carried.clear()
        return None
    for key, pipe in _carried.items():
        if key.startswith(prefix):
            return pipe
    return None


def _shared_inpaint() -> Any:
    key = f"inpaint-shared:{gen_model()}"
    if key not in _pipes:
        if any(not k.startswith("text2img:") for k in _pipes):
            unload()
        from diffusers import AutoPipelineForInpainting

        # Same weights as generation: nothing more to download or hold in memory.
        pipe = AutoPipelineForInpainting.from_pipe(_text2img())
        pipe.set_progress_bar_config(disable=True)
        _pipes[key] = pipe
    return _pipes[key]


def _instruct() -> Any:
    from diffusers import StableDiffusionInstructPix2PixPipeline

    return _load("instruct", edit_model(), StableDiffusionInstructPix2PixPipeline)


def _steps(default_turbo: int, default_other: int) -> int:
    try:
        return max(1, int(os.environ.get("LOCAL_STEPS", "")))
    except ValueError:
        return default_turbo if _is_turbo(gen_model()) else _speed_steps(default_other)


def size_for(api_size: str, base: int = 512) -> tuple[int, int]:
    """The model's output size for an API size string: the same shape, short side `base`."""
    try:
        w, h = (int(v) for v in api_size.split("x"))
    except ValueError:
        return base, base
    if w <= 0 or h <= 0:
        return base, base
    scale = base / min(w, h)
    return _round8(w * scale), _round8(h * scale)


def work_size(w: int, h: int, long_side: int = 768) -> tuple[int, int]:
    """The size an input picture is edited at: at most `long_side`, multiples of 8."""
    scale = min(1.0, long_side / max(w, h))
    return _round8(w * scale), _round8(h * scale)


def _round8(v: float) -> int:
    return max(64, int(round(v / 8)) * 8)


# LOCAL_DEBUG_STAGES=1 (backend/.env): each step of a face swap saved as a PNG in
# backend/debug/<time>/ (the rough swap, the head's area, the head drawn again, the second
# swap, settled, the edge drawn over, the result), to see which step spoils what. Off by
# default: the user's photos are written to the disk. PNG keeps no camera data (EXIF).
DEBUG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug")
_stage_dir: str | None = None


# How long the last swap's steps took and how often models were loaded (see _timed): one
# line in the log after each swap, numbers and step names only: never a photo, a path, a
# prompt or an identity. cold: the first request in this worker process.
timing: dict[str, Any] = {}
_timed_requests = 0
# Where a request's time goes apart from its steps (_spent): loading the models told apart
# from drawing with them, so a slow step can be read as loads or as work.
SPENT = ("model_load", "controlnet_load", "adapter_load", "diffusion", "swapper")
TIMING_KEYS = ("op", "n", "cold", "speed", "ok", "total_ms", "stages", "adapter_loads", "swapper_loads",
               "inpaint_ready", "fallback", "oom_retries",
               *(f"{kind}_{what}" for kind in SPENT for what in ("ms", "calls")))


def _lap(stage: str) -> None:
    """The time since the last lap (or the start) is the step `stage`'s."""
    if not timing:
        return
    now = time.perf_counter()
    timing["stages"].append({"stage": stage, "ms": round((now - timing["_last"]) * 1000)})
    timing["_last"] = now


@contextlib.contextmanager
def _timed(op: str) -> Iterator[None]:
    """Times one request (its steps: _lap, _stage) and says it in the log when it ends, failed
    or not; what it does and returns are unchanged."""
    import faceswap

    global _timed_requests
    _timed_requests += 1
    start = time.perf_counter()
    loads = faceswap.loads
    timing.clear()
    timing.update(op=op, n=_timed_requests, cold=_timed_requests == 1, speed=speed(), ok=False, stages=[],
                  adapter_loads=0, inpaint_ready=any(k.startswith("inpaint") for k in [*_pipes, *_carried]), _last=start)
    try:
        yield
        timing["ok"] = True
    finally:
        timing["total_ms"] = round((time.perf_counter() - start) * 1000)
        timing["swapper_loads"] = faceswap.loads - loads
        timing["fallback"] = checks.get("redrawn") is False or any("kaba haliyle" in a for a in advice)
        _note("timing " + json.dumps({k: timing[k] for k in TIMING_KEYS if k in timing}))


@contextlib.contextmanager
def _spent(kind: str) -> Iterator[None]:
    """Adds the time of what runs inside to `kind`'s total in the request's timing (SPENT),
    and counts it; nothing when no request is timed. What runs inside is unchanged."""
    if not timing:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        if timing:
            timing[f"{kind}_ms"] = timing.get(f"{kind}_ms", 0) + round((time.perf_counter() - start) * 1000)
            timing[f"{kind}_calls"] = timing.get(f"{kind}_calls", 0) + 1


def _swapped(*args: Any, **kwargs: Any) -> Any:
    """faceswap.swap, its time counted (_spent)."""
    import faceswap

    with _spent("swapper"):
        return faceswap.swap(*args, **kwargs)


def _stage(name: str, img: Image.Image | None) -> None:
    """Saves one step of the swap when LOCAL_DEBUG_STAGES=1; never fails the swap. Its time
    (since the last step) is kept (_lap); saving it is not counted."""
    global _stage_dir
    _lap(name)
    if img is None or os.environ.get("LOCAL_DEBUG_STAGES", "") != "1":
        return
    try:
        if _stage_dir is None:
            _stage_dir = os.path.join(DEBUG_DIR, time.strftime("%Y%m%d-%H%M%S"))
            os.makedirs(_stage_dir, exist_ok=True)
            _note(f"swap steps saved in {_stage_dir}")
        img.save(os.path.join(_stage_dir, f"{name}.png"))
    except Exception as e:  # a full disk, no permission: the swap goes on
        _note(f"a swap step could not be saved: {type(e).__name__}: {e}")
    finally:
        if timing:
            timing["_last"] = time.perf_counter()


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def is_black(img: Image.Image) -> bool:
    """A picture with nothing in it: what broken half-precision maths (NaN) decodes to."""
    return max(hi for _, hi in img.convert("RGB").getextrema()) <= 4


def work_side() -> int:
    """The longest side a fill is drawn at: by the device, the speed and _side_cap."""
    # A 4 GB card manages 640 with attention slicing; more detail where the photo is sharp.
    side = 512 if device() == "cpu" else 640 if gpu()[1] < 6 else 768
    chosen = SPEEDS[speed()]
    if chosen["side"]:
        side = min(side, chosen["side"])
    for cap in (_side_cap, side_override, SAFE_SIDE if _safe else None):
        if cap:
            side = min(side, cap)
    return side


def out_of_memory(e: BaseException) -> bool:
    """e says the graphics card's (or the computer's) memory ran out."""
    words = f"{type(e).__name__} {e}".lower()
    return any(w in words for w in ("outofmemory", "out of memory", "not enough memory", "alloc_failed", "failed to allocate"))


def _without_frames(e: BaseException) -> BaseException:
    """e with its traceback and those of the exceptions it came from dropped."""
    seen = e
    while seen is not None:
        seen.__traceback__ = None
        seen = seen.__cause__ or seen.__context__
    return e


def _count_oom() -> None:
    """One more drawing again after running out of memory, in the request's timing."""
    if timing:
        timing["oom_retries"] = timing.get("oom_retries", 0) + 1


def _make(make: Any) -> Any:
    """make(), and after running out of memory: the memory freed (the models unloaded) and
    make() once more with the models sitting tighter on the card (see _tight), the picture
    kept as large; then at each smaller size of OOM_SIDES; then a clear error."""
    global _side_cap, _tight
    try:
        return make()
    except Exception as e:
        if not out_of_memory(e):
            raise
        # Without its traceback: the traceback keeps every frame of the failed drawing alive,
        # with the model and its working memory on the card, so unload() freed nothing (a
        # user's log: 0.4 of 4 GB free on the card after "freeing memory", then a crash).
        first = _without_frames(e)
    while device() == "cuda" and _tight < TIGHT_STEPS:
        _tight += 1
        _count_oom()
        how = "only the running part" if _tight == 1 else "streamed piece by piece"
        _note(f"out of memory ({type(first).__name__}; {memory()}); freeing memory and drawing again "
              f"with the model {how} on the graphics card")
        unload()
        try:
            return make()
        except Exception as e:
            if not out_of_memory(e):
                raise
    for side in OOM_SIDES:
        if side >= work_side():
            continue
        _note(f"out of memory ({type(first).__name__}; {memory()}); freeing memory and drawing again at {side} px")
        _count_oom()
        unload()
        _side_cap = side
        try:
            return make()
        except Exception as e:
            if not out_of_memory(e):
                raise
    unload()
    raise RuntimeError("ekran kartının belleği yetmedi, küçük boyutta da olmadı: Hız'ı 'Hızlı' yap, tarayıcıdaki "
                       f"diğer sekmeleri ve oyunları kapatıp yeniden dene ({type(first).__name__}: {str(first)[:120]})") from first


def cudnn_off_for_fp16() -> bool:
    """After a black picture on a GTX 16 card in fp16: cuDNN off, remembered, and True so the
    picture is made once more. These cards have no tensor cores, and cuDNN's fp16 kernels can
    give NaN on them; PyTorch's own convolutions are slower but free of that, and cost no
    memory, unlike fp32. False when it is not such a card or cuDNN is already off."""
    try:
        import torch
    except ImportError:
        return False
    if not needs_cudnn_benchmark(gpu()[0]) or not torch.backends.cudnn.enabled:
        return False
    torch.backends.cudnn.enabled = False
    data = _state()
    data["cudnn_off"] = True
    try:
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except OSError:
        pass
    _note("black picture in fp16 on a GTX 16 card: cuDNN off (kept), the picture is made again")
    return True


def _precision_guards() -> list[str]:
    """For a black picture's error: which fp32 guards were on and where a NaN was seen."""
    import sys

    functional = sys.modules.get("torch.nn.functional")
    on = bool(getattr(getattr(functional, "scaled_dot_product_attention", None), "_full_precision", False))
    seen = [n for n in _precision_notes if "NaN" in n]
    torch = sys.modules.get("torch")
    cudnn = getattr(getattr(getattr(torch, "backends", None), "cudnn", None), "enabled", None)
    return [f"attention fp32: {'on' if on else 'off'}", f"cuDNN: {'off' if cudnn is False else 'on'}", *seen]


# After a black picture in fp16 the picture is drawn once more the safe way before anything
# else: cuDNN off (GTX 16 cards, cudnn_off_for_fp16), the decoder in fp32 as always, smaller
# (SAFE_SIDE) and in one pass (no last touch, _refine). Only then full precision, and only on
# a computer with the memory for it (fp32_affordable): on 8 GB fp32 froze the whole computer.
SAFE_SIDE = 448
_safe = False


def _safe_make(make: Any) -> Any:
    """make() drawn the safe way (see SAFE_SIDE)."""
    global _safe
    was = _safe
    _safe = True
    try:
        return _make(make)
    finally:
        _safe = was


def _black_cause() -> str:
    """Why a picture came out black, in words, from what the fp32 guards saw (_precision_notes)."""
    if any("NaN" in n for n in _precision_notes):
        return "ekran kartının yarım hassasiyet (fp16) hesabı taştı (NaN)"
    return "nedeni görülemedi (NaN kaydı yok)"


def _checked(make: Any, drawn: Any = lambda out: out) -> Any:
    """Runs make() (which fetches its pipeline itself; see _make for running out of memory)
    and handles a black result: once more the safe way (SAFE_SIDE), then in full precision
    where the computer has the memory, then an error. drawn(out) is the part the model drew.
    A picture hidden by the safety checker is not handled here: _fill refuses it (Blocked)."""
    _note("making a picture")
    _precision_notes.clear()
    out = _make(make)
    _note(f"picture made ({memory()})")
    if is_black(drawn(out)) and device() == "cuda" and not full_precision():
        cudnn = cudnn_off_for_fp16()
        _note(f"black picture in fp16 ({_black_cause()}): drawn again at most {SAFE_SIDE} px in one pass"
              f"{', cuDNN off' if cudnn else ''}")
        out = _safe_make(make)
    if is_black(drawn(out)) and device() == "cuda" and not full_precision():
        if not fp32_affordable():
            _note(f"black picture in fp16 also the safe way; not switching to fp32 with {total_ram_gb():.0f} GB memory")
            raise RuntimeError(
                f"model boş (siyah) bir resim üretti, güvenli ayarla ({SAFE_SIDE} piksel, tek geçiş) yeniden "
                f"denendiğinde de. Neden: {_black_cause()}. Bu bilgisayarın belleği ({total_ram_gb():.0f} GB) tam "
                "hassasiyete (fp32) yetmediği için kendiliğinden geçilmedi; geçseydi bilgisayar donabilirdi. Bir kez "
                "daha dene; sık oluyorsa backend/.env dosyasına LOCAL_FP32=1 yazabilirsin, ama o zaman diğer "
                "programları kapat (the model returned a black picture"
                + "".join("; " + n for n in _precision_guards()) + ")"
            )
        remember_full_precision("a black picture in fp16")
        unload()
        out = _make(make)
    if is_black(drawn(out)):
        _note("black picture also in full precision")
        raise RuntimeError(
            "model boş (siyah) bir resim üretti; isteği biraz değiştirip yeniden dene "
            "(the model returned an empty black picture)"
        )
    return out


# A new picture on a small card (or the processor) is drawn at 512 and enlarged twice by the
# super-resolution network: about twice as fast as drawing at 768, and in less memory.
GENERATE_SMALL = 512


def generate_side() -> tuple[int, bool]:
    """The long side a new picture is drawn at, and whether it is enlarged twice after."""
    import upscale

    small = device() == "cpu" or gpu()[1] < 6 or _is_turbo(gen_model())
    if small or SPEEDS[speed()]["side"]:
        return GENERATE_SMALL, upscale.available()
    return 768, False


def generate(prompt: str, api_size: str) -> bytes:
    side, enlarge = generate_side()

    def make() -> Image.Image:
        pipe = _text2img()
        turbo = _is_turbo(gen_model())
        w, h = size_for(api_size if api_size != "auto" else "1024x1024", min(side, SAFE_SIDE) if _safe else side)
        with _spent("diffusion"):
            return pipe(
                prompt=prompt,
                width=w,
                height=h,
                num_inference_steps=_steps(1, 25),
                guidance_scale=0.0 if turbo else 7.0,
                **_progress(pipe),
            ).images[0]

    with _lock:
        out = _checked(make)
        if enlarge:
            out = _enlarge(out, (out.width * 2, out.height * 2))
        return _png(out)


def edit(prompt: str, image: Image.Image, mask: Image.Image | None, strength: float | None = None, lines: bool | str = False,
         keep_print: bool = False) -> bytes:
    """The edited picture, at the size it came in. strength (masked edits): how far the
    painted area may move from the photo; 1 ignores what was there, lower keeps the pose.
    lines (masked edits): follow the lines with the ControlNet, "person" or "photo" (see
    LINE_MODES; True means "person"). keep_print (masked edits): the print and writing on the
    clothes in the area are put back from the photo after (see printed)."""
    lines = "person" if lines is True else lines if lines in LINE_MODES else ""
    original_size = image.size
    rgb = image.convert("RGB")

    if mask is not None and NUDITY.search(_fold(prompt)):
        raise Blocked("bu istek yapılamaz: fotoğraftaki kişiyi soyan ya da çıplak gösteren değişiklik yapılmaz "
                      "(requests for nudity are refused)")
    if mask is not None:
        with _lock:
            out, _ = _checked(lambda: _fill(prompt, rgb, mask, strength, lines, keep_print), drawn=lambda r: r[1])
        return _png(out)

    def make() -> Image.Image:
        # Read at each try: after running out of memory (_make) it is drawn smaller.
        source = rgb.resize(work_size(*original_size, long_side=edit_side()), Image.LANCZOS)
        pipe = _instruct()
        with _spent("diffusion"):
            result = pipe(
                prompt=prompt,
                image=source,
                num_inference_steps=int(os.environ.get("LOCAL_EDIT_STEPS", "") or 0) or _speed_steps(20),
                image_guidance_scale=1.5,
                guidance_scale=7.5,
                **_progress(pipe),
            )
        _refuse_hidden(result)
        return result.images[0]

    with _lock:
        # Back at the photo's size by the super-resolution network: detail, not stretching.
        return _png(_enlarge(_checked(make), original_size))


def edit_side() -> int:
    """The long side a whole-picture edit is drawn at: 768 on a graphics card (640 on one with
    less than 6 GB, as work_side: 768 filled a 4 GB card), 512 on the processor, held to the
    speed's size and the caps of work_side (memory, training)."""
    side = 512 if device() == "cpu" else 640 if gpu()[1] < 6 else 768
    for cap in (SPEEDS[speed()]["side"], _side_cap, side_override, SAFE_SIDE if _safe else None):
        if cap:
            side = min(side, cap)
    return side


def repaint_area(mask: Image.Image, size: tuple[int, int]) -> Image.Image:
    """White where the user painted (alpha 0 in our masks), black elsewhere, at `size`."""
    alpha = mask.convert("RGBA").getchannel("A")
    area = alpha.point(lambda a: 255 if a == 0 else 0)
    return area if area.size == size else area.resize(size, Image.NEAREST)


def crop_box(area: Image.Image, side: int = 512) -> tuple[int, int, int, int] | None:
    """The part of the picture to work on: the painted area with room around it (the model
    needs to see what surrounds it), at least `side` pixels where the picture allows."""
    box = area.getbbox()
    if box is None:
        return None
    W, H = area.size
    x0, y0, x1, y1 = box
    pad = max(32, int(0.3 * max(x1 - x0, y1 - y0)))
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    for lo, hi, limit in ((0, 2, W), (1, 3, H)):
        a, b = (x0, x1) if lo == 0 else (y0, y1)
        need = min(limit, side) - (b - a)
        if need > 0:
            a, b = a - need // 2, b + need - need // 2
        shift = max(0, -a) - max(0, b - limit)
        a, b = max(0, a + shift), min(limit, b + shift)
        if lo == 0:
            x0, x1 = a, b
        else:
            y0, y1 = a, b
    return x0, y0, x1, y1


def _fill(prompt: str, rgb: Image.Image, mask: Image.Image, strength: float | None = None,
          lines: str = "", keep_print: bool = False, side: int = 512,
          identity: Any = None, points: Any = None, refine: bool = True, avoid: str = "",
          pose_scale: float | None = None, pose_end: float = 1.0) -> tuple[Image.Image, Image.Image]:
    """Fills the painted area. Returns the whole picture (unchanged outside the area) and
    what the model drew. identity: a face's identity (faceswap.face_id) the drawn face takes,
    when the face-identity adapter is loaded (see _face_id_on). points: a face's 68 points
    (faceswap.face_points), whose pose and expression the drawn face takes (POSE_MODEL).
    refine: the last touch (_refine) may run."""
    from PIL import ImageChops, ImageFilter

    area = repaint_area(mask, rgb.size)
    box = crop_box(area, side)
    if box is None:
        raise RuntimeError("değişecek yer boyanmamış (the mask is empty)")
    crop, crop_area = rgb.crop(box), area.crop(box)
    long_side = work_side()
    chosen = SPEEDS[speed()]
    w, h = work_size(*crop.size, long_side=long_side)
    scale = long_side / max(crop.size)
    if scale > 1:  # a small area: enlarge it, the model draws detail at its own size
        w, h = _round8(crop.size[0] * scale), _round8(crop.size[1] * scale)
    pipe, dedicated = _inpaint()
    turbo = not dedicated and _is_turbo(gen_model())
    control, person = None, None
    if lines and dedicated and chosen["lines"]:
        person = _person(rgb)
        control = lines_image(crop, person.crop(box) if person is not None else None, w, h, lines)
        with_lines = _with_lines(pipe) if control is not None else None
        if with_lines is None:
            control = None
        else:
            pipe = with_lines
    scale, end = (FIGURE_SCALE, FIGURE_END) if lines == "figure" else (LINES_SCALE, LINES_END)
    if lines == "figure" and control is not None:
        found = _faces_in(crop)
        if found and max(f["h"] for f in found) < crop.size[1] * FIGURE_SMALL_FACE:
            prompt += FIGURE_WORDS  # far away: the model's habit is a close portrait
    if points is not None and dedicated and control is None:
        import faceswap

        with_pose = _with_pose(pipe)
        if with_pose is not None:
            pipe, control, scale, end = (with_pose, faceswap.pose_image(points, box, (w, h)),
                                         POSE_SCALE if pose_scale is None else pose_scale, pose_end)
    _note(f"filling {box} at {w}x{h} with {'the inpainting model' if dedicated else gen_model()}"
          f"{', keeping the lines' if control is not None else ''}")
    # The safety checker often mistakes bare arms and big muscles for nudity. A flagged result
    # is drawn again (another seed), the later tries saying plainly that the person is dressed.
    face = _face_px(rgb)
    for attempt in range(BLOCKED_RETRIES + 1):
        result = _fill_once(pipe, prompt if attempt == 0 else prompt + DRESSED, turbo, dedicated, crop, crop_area, w, h, strength,
                            control, identity, scale, end, avoid)
        flagged = _flagged(result, crop, crop_area, w, h, face * (w / crop.size[0]) ** 2 if face else None)
        if not flagged:
            break
        _note(f"the safety checker hid try {attempt + 1}")
    if flagged:
        _refuse_hidden(None)
    drawn = result.images[0]
    if (refine and dedicated and chosen["refine"] and not _safe and (strength is None or strength > REFINE_STRENGTH + 0.15)
            and os.environ.get("LOCAL_REFINE", "1") != "0"):
        drawn = _refine(pipe, prompt, drawn, crop, crop_area, w, h, person.crop(box) if control is not None else None,
                        face * (w / crop.size[0]) ** 2 if face else None, lines, identity)
    # Light and sharpness are matched only for changes that keep what was there (looks, hair,
    # the last touch); a new costume or background is meant to differ from the photo.
    keeps = strength is not None and strength <= 0.85
    filled = settle(_enlarge(drawn, crop.size), crop, crop_area, keeps)
    out = rgb.copy()
    # Soft edges: the painted area (slightly widened) blends into the photo around it.
    blend = crop_area.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(4))
    if keep_print:
        print_area = printed(crop, crop_area)
        if print_area is not None:
            _note("putting the print on the clothes back")
            blend = ImageChops.subtract(blend, print_area)
    out.paste(Image.composite(filled, crop, blend), box[:2])
    return out, drawn


def printed(crop: Image.Image, area: Image.Image) -> Image.Image | None:
    """Where the photo has a print, writing or a logo inside `area` (white, soft edged), or
    None: small sharp marks that stand out from the cloth around them. Folds and shading
    change slowly and are left to the model; bare skin is never a print."""
    import numpy as np
    from PIL import ImageFilter

    try:
        import cv2
    except ImportError:
        return None
    gray = np.asarray(crop.convert("L"))
    k = max(5, round(max(crop.size) * 0.04)) | 1  # wider than a letter's stroke
    cloth = cv2.medianBlur(gray, min(k, 255))
    marks = (np.abs(gray.astype(np.int16) - cloth.astype(np.int16)) > 35).astype(np.uint8) * 255
    inside = np.asarray(area.convert("L")) >= 128
    marks[~inside | skin(crop)] = 0
    marks = cv2.morphologyEx(marks, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    # Lone specks (fabric texture, noise) are not a print.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(marks, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(6, gray.size // 20000)
    marks = np.where(keep[labels], 255, 0).astype(np.uint8)
    if not marks.any():
        return None
    marks = cv2.dilate(marks, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return Image.fromarray(marks).filter(ImageFilter.GaussianBlur(1.5))


def _refine(pipe: Any, prompt: str, drawn: Image.Image, crop: Image.Image, crop_area: Image.Image, w: int, h: int,
            person: Image.Image | None, face: float | None = None, mode: str = "person", identity: Any = None) -> Image.Image:
    """The last touch: the new part drawn over once more, lightly, as a whole with the photo
    around it, which straightens what came out crooked or melted (hands, arm lines, edges).
    With the lines of the first result, when they were followed, so the shapes stay."""
    if on_stage is not None:
        on_stage("refine", "")
    first = Image.composite(drawn, crop.resize((w, h), Image.LANCZOS), crop_area.resize((w, h), Image.BILINEAR))
    control = lines_image(first, person, w, h, mode or "person") if person is not None else None
    result = _fill_once(pipe, prompt + REFINE, False, True, first, crop_area, w, h, REFINE_STRENGTH, control, identity)
    if _flagged(result, crop, crop_area, w, h, face):
        _note("the safety checker hid the last touch; the first result is kept")
        return drawn
    return result.images[0]


def _enlarge(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """img at `size`; enlarged by the super-resolution network when it can be, so the drawn
    part gets detail like the photo around it instead of being stretched."""
    try:
        import upscale

        if upscale.available():
            return upscale.resize(img, size, device())
    except Exception as e:  # out of memory or a broken file: plain resizing
        _note(f"super-resolution failed, resized instead: {type(e).__name__}: {e}")
    return img.resize(size, Image.LANCZOS)


# Sharpen: smaller pictures come back bigger, up to twice and up to this long side (the size
# the page works at); bigger ones at their own size.
SHARPEN_MAX = 1536


def sharpen_size(size: tuple[int, int]) -> tuple[int, int]:
    w, h = size
    k = min(2.0, SHARPEN_MAX / max(w, h))
    if k <= 1:
        return w, h
    return round(w * k), round(h * k)


def sharpen(image: Image.Image) -> bytes:
    """The picture sharper: redrawn by the super-resolution network, bigger when small (see
    sharpen_size), else at its own size (drawn 4x and brought back down, which cleans blur
    and compression blocks)."""
    import upscale

    if not upscale.available():
        raise RuntimeError("netleştirme modeli bulunamadı; uygulamayı yeniden kur (super-resolution model missing)")
    rgb = image.convert("RGB")
    with _lock:
        _note(f"sharpening {rgb.size} to {sharpen_size(rgb.size)}")
        out = upscale.enlarge4(rgb, device())
    return _png(keep_texture(out.resize(sharpen_size(rgb.size), Image.LANCZOS), rgb))


# The last touch over a new face: redrawn lightly by the inpainting model at the photo's own
# size, with the lines kept, so it takes the photo's light, skin and sharpness (the swapper
# draws 128 px; a face from another photo has other light). Low enough to keep who it is.
SWAP_BLEND = 0.3
SWAP_PROMPT = "photo of a face, natural skin texture, realistic skin pores, natural lighting, detailed eyes, sharp focus"
SWAP_MODES = ("swap", "paste", "head")
# What is drawn where the old head was (cleared before the new one is put on), and over the
# whole new head to join it to the photo.
CLEAR_PROMPT = "photo, empty background, neck, shirt collar, natural lighting"
# When the safety checker hid that clearing: once more, lighter and asking for clothes, not a
# neck (takım: hidden at 1.0 with either prompt; shown at 0.7, with some of the old head left).
CLEAR_AGAIN_PROMPT = "photo, empty background, suit jacket, shirt collar, natural lighting"
CLEAR_AGAIN_STRENGTH = 0.7
HEAD_PROMPT = "photo of a person, natural hair, natural skin texture, natural lighting, sharp focus"
HEAD_BLEND = 0.35
# "swap": after the swapper, the whole head (face, hair, ears) is drawn again by the
# inpainting model told who the person is (IP-Adapter FaceID: their ArcFace identity), in
# the photo's pose and light; then swapped once more. A face from another photo is redrawn
# as if it had been in this one, with hair like theirs, instead of a pasted 128 px face.
# On a blurry meme, by ArcFace against another photo of the person: swapper only 0.63,
# drawn again and swapped 0.69 (the same thing done by a big online model read 0.52).
# IP-Adapter FaceID by h94 (Hu Ye et al.), about 90 MB; like the InsightFace models it reads,
# for non-commercial use only.
FACE_ID = ("h94/IP-Adapter-FaceID", "ip-adapter-faceid_sd15.bin")
REDRAW_PROMPT = "photo of a person, natural hair, natural skin, natural lighting"
# What would make the last swap better (faceswap.advise), said under its result.
advice: list[str] = []
# How alike the last swap's new face is to the person (faceswap.verdict, the common 0-100
# scale): {"arcface", "sface", "detail", "doubt", "low_detail"}, and what was done: {"mode",
# "faces" (heads drawn again), "redrawn", "glasses_off", "beard_off", "front" (something in front of the
# face put back)}; told to the brain as text.
checks: dict[str, Any] = {}

# The person's hair, as the user describes it once (kept in the browser): "style:colour".
HAIR_STYLES = {"short-straight": "short straight", "short-curly": "short curly", "long-straight": "long straight",
               "long-curly": "long curly", "wavy": "wavy", "buzz": "buzz cut", "bald": "bald head"}
HAIR_COLOURS = {"black": "black", "brown": "brown", "blond": "blond", "red": "red", "grey": "grey"}


# The user's own words for how a swapped head should look ("doğal cilt dokusu"), at most this long.
EDIT_PROMPT_MAX = 300


def look_prompt(base: str, wanted: str = "", hair: str = "", glasses: bool = False, expression: str = "") -> str:
    """What the model drawing a new head is told: the fixed prompt first (what keeps it a
    natural photo of the person, never replaced), then what the user asked it to look like
    (wanted, in English), then the hair (hair_words), the glasses and the photo's expression
    (faceswap.expression). The model reads the start of a prompt best, so the fixed part leads."""
    wanted = " ".join((wanted or "").split()).strip(" ,.;")[:EDIT_PROMPT_MAX]
    return base + (f", {wanted}" if wanted else "") + hair + (", wearing eyeglasses" if glasses else "") + expression


def hair_ok(hair: str) -> bool:
    style, _, colour = (hair or "").partition(":")
    return (not style or style in HAIR_STYLES) and (not colour or colour in HAIR_COLOURS)


def hair_words(hair: str) -> str:
    """The hair in the words of the redraw prompt (", short curly black hair"); "" for none."""
    if not hair_ok(hair):
        return ""
    style, _, colour = (hair or "").partition(":")
    if style == "bald":
        return ", bald head"
    words = " ".join(w for w in (HAIR_STYLES.get(style, ""), HAIR_COLOURS.get(colour, "")) if w)
    return f", {words} hair" if words else ""


def hair_room(hair: str) -> float | None:
    """How far past the old head the new hair may be drawn (faceswap.heads): near it, unless
    the person's hair is long or wavy (or not told), which needs the whole oval."""
    import faceswap

    style = (hair or "").partition(":")[0]
    return faceswap.HAIR_ROOM if style in ("short-straight", "short-curly", "buzz", "bald") else None


# The model draws a stranger's face younger and rounder than they are (a teenager comes out a
# child, a soft, round face on a grown man's body): told not to. A child's own face keeps its
# identity (FaceID); this only stops the drift.
CHILD_FACE = ", child, kid, baby face, chubby cheeks, round childish face"
# A face drawn smaller than the old one leaves a strip of the head's area under its chin, which
# the model fills with a white turtleneck round the neck (over the photo's shirt and tie).
NO_COLLAR = ", turtleneck, high collar, scarf, neck ring"
# Heads drawn again came out with a white stud in the ear that neither photo had (takım and
# ceket memes, a face photo with no earring). One term: the words the negative already loses
# at 77 tokens stay the same (see fit_prompt).
NO_EARRINGS = ", earrings"


REDRAW_STRENGTH = 0.7
NO_GLASSES = ", eyeglasses, glasses, sunglasses"  # kept off a head drawn for a person without
NO_BEARD = ", beard, mustache, goatee, stubble"  # where the old face's beard was, for a person without
BEARD_PROMPT = "clean shaven chin and upper lip, smooth skin"
GLASSES_PROMPT = "natural eyes, bare face without glasses, skin"  # where the old face's glasses were  # the pose and the light of the photo stay; the face and hair are new
# The old face's pose and expression (its 68 points, faceswap.face_points) kept in the head
# drawn again: ControlNet 1.1 OpenPose by lllyasviel (about 0.7 GB in fp16; CreativeML
# OpenRAIL-M), given the points as OpenPose draws a face, and told them in words
# (faceswap.expression). Without it the model drew a talking, turned meme face with a closed
# mouth, looking ahead; with it the mouth stays open and the head turned, and the face read
# as alike or more (ArcFace 0.70 -> 0.72).
POSE_MODEL = "lllyasviel/control_v11p_sd15_openpose"
POSE_SCALE = 1.3


def redraw_on() -> bool:
    # On at every speed: the redraw is what makes the new face look like the person, and the
    # training's tries run at the fast speed. LOCAL_REDRAW=0 turns it off.
    return os.environ.get("LOCAL_REDRAW", "1") != "0"


def _face_id_on(pipe: Any) -> bool:
    """Loads the face-identity adapter into the inpainting pipeline (from the cache, else
    downloaded); False when it can't be had (then faces are not drawn again)."""
    global _face_id_missing
    if _face_id_missing:
        return False
    repo, weights = FACE_ID
    errors = []
    for local_only in (True, False):
        try:
            # image_encoder_folder=None: the identity is given (ArcFace), no image is read.
            with _spent("adapter_load"):
                pipe.load_ip_adapter(repo, subfolder=None, weight_name=weights, image_encoder_folder=None,
                                     local_files_only=local_only)
            pipe.set_ip_adapter_scale(1.0)
            if timing:
                timing["adapter_loads"] += 1
            return True
        except Exception as e:  # not downloaded and no internet
            errors.append(f"{type(e).__name__}: {e}")
    _face_id_missing = True  # not again until the app restarts: each try can wait on the network
    _note(f"face identity adapter not available, faces are not drawn again: {errors[-1]}")
    return False


def _face_id_off(pipe: Any) -> None:
    """The adapter out again: every other fill runs without an identity."""
    try:
        pipe.unload_ip_adapter()
        _ease(pipe)  # unloading puts back plain attention, without the pieces
    except Exception as e:
        _note(f"could not unload the face identity adapter, reloading the model: {e}")
        unload()


class _Identity:
    """The face-identity adapter loaded once for several drawings, not once per drawing (a
    user's log: adapter_loads 3 for one head). on() loads it into the current fill-in
    pipeline when that one doesn't have it yet (the model may have been loaded again in
    between, after running out of memory or in full precision); off() takes it out again."""

    def __init__(self) -> None:
        self.pipe: Any = None

    def on(self) -> Any:
        pipe = _inpaint()[0]
        if pipe is not self.pipe:
            self.off()
            if not _face_id_on(pipe):
                raise RuntimeError("yüz modeli yüklenemedi (the face identity adapter could not be loaded)")
            self.pipe = pipe
        return pipe

    def off(self) -> None:
        pipe, self.pipe = self.pipe, None
        if pipe is not None:
            _face_id_off(pipe)


def _hair_watch(picture: Image.Image, hair: Any, heads: list[Any]) -> list[Any]:
    """For each head the hair from a hair photo goes on: its face (kps), the old hair there and
    where the new hair is put; and their numbers written down once (the hair's own photo, where
    it lands, how the two faces are posed). Numbers only: no picture, place or words. Never
    fails the swap; nothing with LOCAL_HAIR_METRICS=0."""
    import faceswap

    if os.environ.get("LOCAL_HAIR_METRICS", "1") == "0":
        return []
    out = []
    try:
        _, src_hair, src_kps = hair
        _note(f"hair: source {_numbers(faceswap.hair_metrics(src_hair, src_kps))}")
        for n, head in enumerate(heads):
            kps = faceswap.old_face_kps(picture, head)
            if kps is None:
                continue
            placed = faceswap.placed_hair(hair, kps, picture.size, picture)
            old = faceswap.hair_mask(picture, kps)
            _note(f"hair {n}: pose {_numbers(faceswap.hair_pose(src_kps, kps))}")
            if old is not None:
                _note(f"hair {n}: 0_old {_numbers(faceswap.hair_metrics(old, kps))}")
            _note(f"hair {n}: 1_placed {_numbers(faceswap.hair_metrics(placed, kps))}")
            out.append((n, kps, old, placed))
    except Exception as e:  # a measure only
        _note(f"hair not measured: {type(e).__name__}")
    _lap("hair_metrics")
    return out


def _hair_note(watch: list[Any], step: str, photo: Image.Image, now: Image.Image | None) -> None:
    """The hair of each watched head (_hair_watch) as it is after `step` in `now`: its numbers
    and how much of the old hair, where the new is not, is left as it was or still hair."""
    import faceswap

    if not watch or now is None:
        return
    try:
        for n, kps, old, placed in watch:
            seen = faceswap.hair_mask(now, kps)
            got = {} if seen is None else faceswap.hair_metrics(seen, kps)
            if old is not None:
                got.update(faceswap.old_hair_left(old, placed, photo, now, seen))
            _note(f"hair {n}: {step} {_numbers(got)}")
    except Exception as e:
        _note(f"hair not measured: {type(e).__name__}")
    _lap("hair_metrics")


def _numbers(got: dict[str, Any]) -> str:
    return ", ".join(f"{k} {'-' if v is None else v}" for k, v in got.items())


def _redraw_heads(picture: Image.Image, heads: list[Any], hair: str = "", glasses: bool = False,
                  kept: list[Image.Image | None] | None = None, wanted: str = "",
                  used: list[str] | None = None) -> Image.Image | None:
    """picture with each head (faceswap.heads) drawn again with its identity, or None when
    that can't be done here (no inpainting model or no adapter). hair: the person's hair in
    the prompt's words (hair_words). glasses: the person wears glasses (in their photo);
    without, glasses are kept off the head drawn (the old face's own may linger otherwise).
    kept: for each head, what is not drawn again (white: hair from another photo, put_hair);
    the hair is not described for such a head (its own hair is there, the words would only
    fight it). wanted: what the user asked the head to look like, in English (look_prompt).
    used: the prompts given to the model are added to it (for the answer's prompt_used)."""
    import faceswap

    if not heads:
        return None
    if not _inpaint()[1]:
        _redraw_missed("yüz doldurma (inpainting) modeli yok (no inpainting model)")
        return None
    if not _face_id_on(_inpaint()[0]):
        _redraw_missed("yüz kimliği modeli (IP-Adapter FaceID) yüklenemedi; internet açıkken bir kez daha dene")
        return None
    identity = _Identity()
    identity.pipe = _inpaint()[0]  # it can be had, and stays in for the drawings below
    _note(f"drawing {len(heads)} head(s) again with the new identity")

    def draw(picture: Image.Image, mask: Image.Image, head: Any, prompt: str) -> tuple[Image.Image, Image.Image]:
        # Checked each time: _checked may load the model again (in full precision).
        identity.on()
        return _fill(prompt, picture, mask,
                     REDRAW_STRENGTH, side=256, identity=head.who,
                     points=head.guide if head.guide is not None else head.points, refine=False,
                     avoid=CHILD_FACE + NO_COLLAR + NO_EARRINGS + ("" if glasses else NO_GLASSES))

    # Each drawing is another throw of the dice: on a blurry meme one read 0.56 alike to the
    # person, another 0.69 (ArcFace). With "tries" (see SPEEDS) the most alike is kept.
    tries = SPEEDS[speed()]["tries"]
    try:
        for i, head in enumerate(heads):
            mask = Image.new("RGBA", picture.size, (0, 0, 0, 255))
            drawn_area = head.area.convert("L").point(lambda v: 255 if v > 127 else 0)
            if kept and kept[i] is not None:
                drawn_area = ImageChops.subtract(drawn_area, kept[i].convert("L"))
            mask.putalpha(drawn_area.point(lambda v: 0 if v > 127 else 255))  # transparent = drawn
            own_hair = bool(kept and kept[i] is not None)
            prompt = look_prompt(REDRAW_PROMPT, wanted, "" if own_hair else hair, glasses,
                                 faceswap.expression(head.points) if head.points is not None else "")
            best, alike = picture, -2.0
            for n in range(tries):
                drawn, _ = _checked(lambda: draw(picture, mask, head, prompt), drawn=lambda r: r[1])
                score = faceswap.likeness(drawn, head.who, head.area) if tries > 1 else 0.0
                _note(f"head drawn again, try {n + 1}: alike {score:.2f}")
                if score > alike:
                    best, alike = drawn, score
            picture = best
            if used is not None and prompt not in used:
                used.append(prompt)
    except Exception as e:  # out of memory, hidden by the safety checker...: the swapper's face stays
        import traceback

        _note(f"the head could not be drawn again, the swapped face is kept: {type(e).__name__}: {e}\n"
              + traceback.format_exc(limit=-6))
        _redraw_missed(f"{type(e).__name__}: {str(e)[:200]}")
        return None
    finally:
        identity.off()  # every other fill runs without an identity
    return picture


def _mouth_check(picture: Image.Image, heads: list[Any]) -> None:
    """Says (log and under the result) when a face that was talking in the photo comes out
    with its mouth closed (faceswap.mouth_closed); measured, nothing changed."""
    import numpy as np

    import faceswap

    for head in heads:
        try:
            new = faceswap._new_points(np.asarray(picture.convert("RGB")), head)
        except Exception as e:  # the points model missing: nothing said
            _note(f"the mouth could not be measured: {type(e).__name__}: {e}")
            return
        if head.points is None or new is None:
            continue
        was, now = faceswap.mouth_gap(head.points), faceswap.mouth_gap(new)
        _note(f"mouth open {was:.2f} in the photo, {now:.2f} after the swap (of its width)")
        if faceswap.mouth_closed(head.points, new):
            advice.append("Fotoğraftaki ağız açıktı (konuşuyordu), sonuçta neredeyse kapandı. "
                          "“bir daha” ile yeniden dene; sonra istersen “şaşkın yap” gibi bir ifadeyle ağzı açtırabilirsin.")


def changed_area(before: Image.Image, after: Image.Image) -> Image.Image:
    """White where `after` differs from `before` (more than JPEG-level noise): what a step drew."""
    return ImageChops.difference(before.convert("RGB"), after.convert("RGB")).convert("L").point(lambda v: 255 if v > 3 else 0)


def _redraw_missed(why: str) -> None:
    """Says under the result that only the rough swap was done (the head was not drawn
    again, the step that makes the face, hair and skin fit) and why: not shown as a full result."""
    advice.append("Yüz yalnızca kaba haliyle değiştirildi: kafayı yeniden çizme adımı çalışmadı, o yüzden saç, "
                  f"ten ve gözler tutmayabilir. Neden: {why}")


# A face swap at "balanced" is drawn at this speed instead: measured (fixed seed, 2 memes),
# fast took 116 and 125 s where balanced took 325 and 307, equally alike (ArcFace and SFace
# 100 / 100); a blurry meme came out a little softer. "quality" and the others stay as chosen.
SWAP_SPEED = {"balanced": "fast"}


def swap(*args: Any, **kwargs: Any) -> bytes:
    """_swap, timed (see _timed): what it does is told there. At SWAP_SPEED's speed for the
    one chosen (unless training has set its own)."""
    global speed_override
    before = speed_override
    if before is None and speed() in SWAP_SPEED:
        speed_override = SWAP_SPEED[speed()]
    try:
        with _timed("swap"):
            return _swap(*args, **kwargs)
    finally:
        speed_override = before


def _swap(image: Image.Image, face: Image.Image | None, everyone: bool = False, mode: str = "swap",
         person: str | None = None, source_person: str | None = None, both: bool = False,
         adjust: dict[str, float] | None = None, preview: bool = False,
         more: list[Image.Image] | None = None, hair: str = "",
         hair_photo: Image.Image | None = None, edit_prompt: str = "",
         used: list[str] | None = None, keep_hair: bool = False) -> bytes:
    """`image` with the face of the person in `face`. mode "swap": their identity drawn into
    this face (its pose, expression and light stay; see faceswap.swap). "paste": their face
    itself, bent, lit and coloured to sit on this head, no pixel drawn by a model
    (faceswap.paste). "head": their head, hair and face (faceswap.head): the old head is
    cleared first (drawn again as background, neck and collar), the new head put on and
    drawn over lightly. "swap" is drawn over lightly
    (SWAP_BLEND). LOCAL_SWAP_BLEND=0 draws nothing over.
    person / source_person: which face (faceswap.PLACES) is changed and which is taken; without
    `face` the face is taken from `image` itself ("soldakinin yüzünü sağdakine koy"). both: the
    two faces (person and source_person, else the right and the left one) trade places.
    adjust: the user's own fit of a new head (faceswap.head). preview: quickly, nothing drawn
    by a model (while the user fits the head). more: other photos of the same person (mode
    "swap"; their identities are averaged, see faceswap.who). hair: the person's hair
    (HAIR, "style:colour"), told to the model that draws the head again. hair_photo: a photo
    whose hair is put on the new head (mode "swap", see faceswap.put_hair) instead of hair
    the model makes up; the model draws only round it. Without it the hair comes from `face`
    itself (LOCAL_OWN_HAIR=0: the model draws it, as before). What would make a better result
    (another photo) is left in `advice`. edit_prompt: what the user wants the new head to look
    like, already in English (local_worker translates it once): added after the fixed prompt
    of each model drawing (look_prompt), never in place of it; not for paste or the preview,
    which draw nothing. used: the prompts given to the model are added to it, the head's own
    drawing first (for the answer's prompt_used); none are kept anywhere else. keep_hair
    (mode "swap"): the hair already in `image` stays as it is ("saçım kalsın"; see
    faceswap.keep_photo_hair) and only the face is the person's; no hair photo is used."""
    import faceswap
    import upscale

    if not faceswap.available():
        raise RuntimeError("yüz değiştirme paketleri kurulu değil: uygulamayı kapatıp yeniden aç, eksik paket açılışta kurulur "
                           "(onnxruntime missing)")
    rgb = image.convert("RGB")
    # The user's words for the look go only where a model draws (not paste, not the preview).
    wanted = "" if mode == "paste" or preview else " ".join((edit_prompt or "").split())[:EDIT_PROMPT_MAX]
    drawn_with: list[str] = used if used is not None else []
    # The person's own hair, from their own photo, unless another photo is given for it (or
    # the face is taken from this photo itself: then whose hair is not clear).
    if keep_hair:
        hair_photo = None
    own_hair = (hair_photo is None and face is not None and not source_person and not keep_hair
                and os.environ.get("LOCAL_OWN_HAIR", "1") != "0")
    if face is None:
        face = rgb
    if both:
        person, source_person = person or "right", source_person or "left"
        if person == source_person:
            raise Blocked("yer değiştirecek iki farklı kişi seç (ör. soldaki ile sağdaki)")
    with _lock:
        if faceswap.missing():
            faceswap.download(lambda what: on_stage("load", what) if on_stage is not None else None)
        global _stage_dir
        _stage_dir = None  # each swap its own folder (LOCAL_DEBUG_STAGES)
        _note(f"{'pasting' if mode == 'paste' else 'swapping'} a face into {rgb.size}{', everyone' if everyone else ''}")
        advice.clear()
        checks.clear()
        checks["mode"] = mode
        if mode == "swap" and not preview and not both:
            try:
                advice.extend(faceswap.advise(rgb, face, person, source_person, bool(more)))
            except faceswap.SwapError:
                pass  # said by the swap itself, below
            _lap("advise")
        if mode == "head" and not preview and not both:
            try:
                gap = faceswap.head_pose_gap(rgb, face, person, source_person)
            except faceswap.SwapError:
                gap = None  # said by the head swap itself, below
            if gap:
                advice.append(gap)
                checks["pose_gap"] = True
        try:
            blend = os.environ.get("LOCAL_SWAP_BLEND", "1") != "0" and not preview
            enlarge = (lambda im: upscale.enlarge4(im, device())) if upscale.available() else None

            # Glasses: the person's own are drawn on them; glasses the old face wore and the
            # person does not are taken off it first (else the new face wears them).
            glasses = False
            if mode == "swap" and blend and redraw_on() and not both:
                glasses = faceswap.glasses(face, source_person) is not None
                worn = None if glasses else faceswap.glasses(rgb, person)
                if worn is not None and _inpaint()[1]:
                    _note("taking the old face's glasses off")
                    mask = Image.new("RGBA", rgb.size, (0, 0, 0, 255))
                    mask.putalpha(worn.point(lambda v: 0 if v > 127 else 255))  # transparent = drawn
                    try:
                        rgb = _checked(lambda: _fill(GLASSES_PROMPT, rgb, mask, 1.0, refine=False, avoid=NO_GLASSES),
                                       drawn=lambda r: r[1])[0].convert("RGB")
                        checks["glasses_off"] = True
                    except Exception as e:  # the head drawn again keeps them off anyway
                        _note(f"the glasses could not be taken off: {type(e).__name__}: {e}")
                # A beard the old face had and the person has not is taken off too: the swapper
                # leaves it, the model draws it again as beard (it sees one), and under the chin,
                # past the head's area, it is not drawn at all (ceket).
                grown = None if faceswap.beard(face, source_person) is not None else faceswap.beard(rgb, person)
                if grown is not None and _inpaint()[1]:
                    _note("taking the old face's beard off")
                    mask = Image.new("RGBA", rgb.size, (0, 0, 0, 255))
                    mask.putalpha(grown.point(lambda v: 0 if v > 127 else 255))  # transparent = drawn
                    try:
                        rgb = _checked(lambda: _fill(BEARD_PROMPT, rgb, mask, 1.0, refine=False, avoid=NO_BEARD),
                                       drawn=lambda r: r[1])[0].convert("RGB")
                        checks["beard_off"] = True
                    except Exception as e:  # the beard stays: the face is swapped as before
                        _note(f"the beard could not be taken off: {type(e).__name__}: {e}")
            # Hair from another photo: read once, put on each head below.
            hair_got = None
            if own_hair:
                hair_photo = face
            if hair_photo is not None and mode == "swap" and blend and redraw_on() and not both:
                hair_got = faceswap.hair_in(hair_photo, long=(hair or "").startswith(("long", "wavy")))
                if hair_got is None:
                    advice.append(("Yüz fotoğrafında saçın görünmüyor" if own_hair else "Saç fotoğrafında saç bulunamadı")
                                  + " (yüz ya da saç seçilemedi), saçı model çizdi. Saçının tamamen göründüğü, "
                                  "önden çekilmiş bir fotoğraf daha iyi sonuç verir.")
            elif hair_photo is not None and mode == "swap" and not both and not own_hair:
                advice.append("Saç fotoğrafı kullanılmadı: kafayı yeniden çizme adımı kapalı (LOCAL_REDRAW=0).")
            _lap("glasses_and_hair_photo")
            filled = None  # a side of the face filled from its other side (head): drawn over
            redrawn = None  # the heads drawn again (swap)

            def one(picture: Image.Image, to: str | None, take: str | None) -> tuple[Image.Image, Image.Image]:
                nonlocal filled, redrawn
                foreheads: list[Any] = []  # "saçım kalsın": the photo's forehead kept on each head
                if mode == "paste":
                    pasted = faceswap.paste(picture, face, everyone, to, take)
                    _lap("paste")
                    return pasted
                if mode == "head":
                    got = faceswap.head(picture, face, everyone, _clear_head if blend else None, to, take, adjust)
                    _lap("head")
                    filled = got[3] if filled is None else ImageChops.lighter(filled, got[3])
                    return got[0], got[1]
                got, changed = _swapped(picture, face, enlarge, everyone, to, take, more=more)
                _stage("1_rough_swap", got)
                if not blend or not redraw_on():
                    return got, changed
                try:
                    heads = faceswap.heads(got, face, everyone, to, take, picture, more, hair_room(hair))
                except faceswap.SwapError:  # the new face not found again: kept as swapped
                    return got, changed
                for n, one_head in enumerate(heads):
                    _stage(f"2_head_area_{n}", one_head.area)
                    _stage(f"2_below_brows_{n}", one_head.below)
                kept = None
                watch: list[Any] = []  # the hair measured at each step (_hair_watch)
                if hair_got is not None:
                    kept = []
                    watch = _hair_watch(picture, hair_got, heads)
                    turned = 0
                    for n, one_head in enumerate(heads):
                        # Not on a face looking another way than the hair's: it would sit askew.
                        at = faceswap.old_face_kps(picture, one_head)
                        if at is not None and faceswap.hair_turned_away(hair_got[2], at):
                            _note(f"hair from the photo not put on head {n}: the faces look different ways")
                            kept.append(None)
                            turned += 1
                            continue
                        put = faceswap.put_hair(got, picture, hair_got, one_head)
                        if put is None:
                            kept.append(None)
                            continue
                        got, heads[n], keep = put
                        kept.append(keep)
                        _stage(f"2_hair_{n}", keep)
                    if turned:
                        checks["hair_turned"] = True
                        advice.append(("Yüz fotoğrafında" if own_hair else "Saç fotoğrafında")
                                      + " baş bu fotoğraftakinden farklı yöne dönük; saç yamuk oturacağı için "
                                      "fotoğraftaki saç konmadı, saçı model çizdi. Aynı yöne bakan ya da önden "
                                      "çekilmiş bir fotoğraf daha iyi sonuç verir.")
                    _note(f"hair from the hair photo put on {sum(k is not None for k in kept)} of {len(heads)} head(s)")
                    _stage("2_hair_on", got)
                    _hair_note(watch, "2_hair_on", picture, got)
                elif keep_hair:
                    # Above the brows the photo itself, not the swapper's: it brings the person's
                    # fringe over the forehead as a dark slab, which the model drew into curls.
                    import numpy as np
                    for one_head in heads:
                        face_part = np.asarray(one_head.below.convert("L"), dtype=np.float32)[..., None] / 255.0
                        got = Image.fromarray((np.asarray(got.convert("RGB"), dtype=np.float32) * face_part
                                               + np.asarray(picture.convert("RGB"), dtype=np.float32) * (1 - face_part)
                                               ).round().astype(np.uint8))
                    _stage("2_photo_above_brows", got)
                    kept = []
                    for n, one_head in enumerate(heads):
                        held = faceswap.keep_photo_hair(picture, one_head)
                        foreheads.append(held[2] if held is not None else None)
                        if held is None:
                            kept.append(None)
                            continue
                        heads[n], keep, _ = held
                        kept.append(keep)
                        _stage(f"2_hair_{n}", keep)
                        _stage(f"2_head_area_kept_{n}", heads[n].area)
                    # The kept forehead (and brows) as in the photo: where the face fades out
                    # `got` still holds some of the swapper's fringe slab.
                    for forehead in foreheads:
                        if forehead is not None:
                            got = Image.composite(picture.convert("RGB"), got.convert("RGB"), forehead.convert("L"))
                    held_on = sum(k is not None for k in kept)
                    _note(f"the photo's own hair kept on {held_on} of {len(heads)} head(s)")
                    if held_on:
                        checks["kept_hair"] = True
                    if held_on < len(heads):
                        advice.append("Fotoğraftaki saç bulunamadı" + (" (bir kafada)" if held_on else "")
                                      + ", o kafanın saçını model yeniden çizdi.")
                again = _redraw_heads(got, heads, hair_words(hair), glasses, kept, wanted=wanted, used=drawn_with)
                if keep_hair and again is not None:
                    # The meme's forehead coloured as the new face: the person's skin, not the old one's.
                    for one_head, forehead in zip(heads, foreheads):
                        if forehead is not None:
                            again = faceswap.forehead_as_face(again, one_head, forehead)
                _stage("3_head_drawn", again)
                _hair_note(watch, "3_head_drawn", picture, again)
                if again is None:
                    return got, changed
                checks["redrawn"] = True
                checks["faces"] = int(checks.get("faces", 0)) + len(heads)
                for one_head in heads:
                    redrawn = one_head.area if redrawn is None else ImageChops.lighter(redrawn, one_head.area)
                # Swapped once more: the drawn face is like the person, the swapper makes it
                # more so (once is as alike as three times, and cleaner).
                try:
                    final, last = _swapped(again, face, enlarge, everyone, to, take, passes=1, more=more)
                except faceswap.SwapError:  # the drawn face not found: it is kept as drawn
                    final, last = again, Image.new("L", again.size, 0)
                # The kept forehead as drawn: where the face fades out the swapper brought the
                # person's fringe back over the brows (a grey band once settled).
                for forehead in foreheads:
                    if forehead is not None:
                        final = Image.composite(again.convert("RGB"), final.convert("RGB"),
                                                forehead.convert("L").filter(ImageFilter.GaussianBlur(2)))
                _stage("4_second_swap", final)
                _hair_note(watch, "4_second_swap", picture, final)
                settled, clean, kept = faceswap.settle_keeping(again, final, last, picture, heads)
                # And coloured once more as the face is now: settling tones the face to the photo,
                # the forehead coloured before it was left paler (ceket).
                for one_head, forehead in zip(heads, foreheads):
                    if forehead is not None:
                        settled = faceswap.forehead_as_face(settled, one_head, forehead)
                _stage("5_settled", settled)
                _hair_note(watch, "5_settled", picture, settled)
                _mouth_check(settled, heads)
                seen = faceswap.verdict(settled, face, heads, more, take)
                _lap("verdict")
                _note(f"alike to the person before settling {clean:.2f}, after {kept:.2f} (ArcFace, raw)"
                      + ("" if seen is None else f"; on the common scale ArcFace {seen.arcface:.0f}, SFace "
                         + ("-" if seen.sface is None else f"{seen.sface:.0f}") + f", detail {seen.detail:.2f}"
                         + (" - in doubt: the judges disagree" if seen.doubt else "")
                         + (" - too blurry to be sure" if seen.low_detail else "")))
                if seen is not None:
                    checks.update(arcface=seen.arcface, sface=seen.sface, detail=seen.detail,
                                  doubt=bool(seen.doubt), low_detail=bool(seen.low_detail))
                if seen is not None and seen.doubt:
                    advice.append(f"Benzerlik şüpheli: iki ayrı yüz tanıma ölçüsü anlaşmıyor (ArcFace {seen.arcface:.0f}, "
                                  f"bağımsız ölçü {seen.sface:.0f}, 100 = aynı kişinin iki fotoğrafı kadar). "
                                  "“bir daha” ile yeniden dene ya da başka bir yüz fotoğrafı ekle.")
                return settled, last

            out, area = one(rgb, person, source_person)
            if both:  # and the other way round: the first face, as it was, on the second
                out, second = one(out, source_person, person)
                area = ImageChops.lighter(area.convert("L"), second.convert("L"))
        except faceswap.SwapError as e:
            raise Blocked(str(e)) from e
        faceswap.unload()  # the graphics card's memory goes to the inpainting model
        _lap("unload")
        # "paste" draws nothing: the face is the photo's own pixels, fitted (see faceswap.paste).
        touched = None  # what the edge drawing changed: it draws a little past the face's area
        if mode != "paste" and blend:
            before = out.convert("RGB")
            edge = look_prompt(HEAD_PROMPT if mode == "head" else SWAP_PROMPT, wanted)
            out = (_blend_face(out, area, prompt=edge, strength=HEAD_BLEND, seam=True, extra=filled) if mode == "head"
                   else _blend_face(out, area, prompt=edge, seam=True))
            if wanted and edge not in drawn_with:
                drawn_with.append(edge)
            touched = changed_area(before, out)
            _stage("6_edge_drawn", out)
        if wanted and not drawn_with:
            advice.append(f"“{wanted}” kullanılamadı: bu ayarla yüzün üstüne model bir şey çizmedi "
                          "(LOCAL_SWAP_BLEND=0 ve kafayı yeniden çizme kapalı ya da çalışmadı).")
        if redrawn is not None:
            area = ImageChops.lighter(area.convert("L"), redrawn.convert("L"))
        # What was in front of the old face (a hand, a phone, a microphone) is put back over
        # the new one, as it was in the photo.
        front = faceswap.occluders(rgb, area) if not preview else None
        _lap("occluders")
        if mode == "swap" and blend and redraw_on():
            checks.setdefault("redrawn", False)  # it was meant to be, and was not
        if front is not None:
            checks["front"] = True
    # Grain and JPEG over all that was drawn: past the face's area the edge drawing was left
    # smooth, a straight line across the chin between it and the blocky meme.
    finish = area.convert("L").point(lambda v: 255 if v > 127 else 0)
    if touched is not None:
        finish = ImageChops.lighter(finish, touched)
    out = match_grain(out, rgb, finish)
    if not preview:
        out = match_jpeg(out, rgb, finish)
    if front is not None:
        out = Image.composite(rgb, out, front)
    _stage("7_result", out)
    return _png(out)


# A new expression of the same face ("uykulu yap", "şaşkın yap"): the face drawn again with
# its own identity (FaceID) and the expression in words, its outline and nose held by the
# pose ControlNet (not its brows, eyes and mouth: those make the old expression); when the
# drawing is not alike enough (a small or blurry face), the identity swapped once more and
# settled like a swap (the swapper keeps some of the new expression, not all).
EXPRESSIONS = {
    "sleepy": "sleepy face, heavy half closed eyelids, tired drowsy eyes, relaxed mouth",
    "surprised": "surprised face, eyes wide open, raised eyebrows, mouth open in surprise",
    "angry": "angry face, furrowed lowered eyebrows, frowning, glaring eyes, tense mouth",
    "happy": "happy face, big genuine smile showing teeth, smiling eyes",
    "laughing": "laughing out loud, mouth wide open, squinting eyes, joyful",
    "sad": "sad face, downturned mouth, raised inner eyebrows, glossy eyes",
    "crying": "crying face, tears running down the cheeks, sad wet eyes, trembling mouth",
    "scared": "scared face, eyes wide with fear, raised eyebrows, mouth slightly open",
    "disgusted": "disgusted face, wrinkled nose, raised upper lip, squinting",
    "bored": "bored unimpressed face, half lidded eyes, flat mouth",
    "winking": "winking one eye, playful smirk",
    "smug": "smug face, one sided smirk, raised eyebrow, confident",
    "confused": "confused face, one eyebrow raised, puzzled look, mouth twisted",
    "shocked": "shocked face, jaw dropped, eyes wide open, eyebrows raised high",
}
EXPRESSION_PROMPT = "photo of a person, "
EXPRESSION_STRENGTH = {"less": 0.7, "": 0.85, "more": 0.95}
EXPRESSION_ALIKE = 0.5  # a drawn face this alike (ArcFace) is kept; less, the identity swapped back
EXPRESSION_FADE = 0.06  # of the face's size: how far its edge fades into the photo
EXPRESSION_POSE_SCALE = 0.8  # the outline held gently: an open mouth drops the chin a little
# The outline is held only on a face this wide (px) or more: on a smaller one the pose
# ControlNet draws its dots into the picture (white beaded lines round the face).
EXPRESSION_POSE_MIN = 300
# The model draws a rough rim along the edge of its area: its area reaches this much (of the
# face's size) past the face, so the rim is outside what is put back (see EXPRESSION_FADE).
EXPRESSION_REACH = 0.07
# A small face drawn on its own: the model's habit is to add glasses and a beaded chain along
# the edge of what it draws (seen as a dotted line round the face).
EXPRESSION_AVOID = ", lipstick, makeup, red lips, flash photography, overexposed face, glowing skin, necklace, chain, beads, jewelry"


def express(image: Image.Image, expression: str, person: str | None = None, level: str = "") -> bytes:
    """`image` with the face of `person` (the biggest without it, see faceswap.PLACES) given
    another expression (EXPRESSIONS), the person still themselves; level "less" or "more"
    changes it less or more. Raises Blocked when it can't be done here."""
    import faceswap
    import upscale

    if expression not in EXPRESSIONS:
        raise Blocked("bu ifadeyi tanımıyorum")
    if not faceswap.available():
        raise RuntimeError("yüz değiştirme paketleri kurulu değil: uygulamayı kapatıp yeniden aç, eksik paket açılışta kurulur "
                           "(onnxruntime missing)")
    rgb = image.convert("RGB")
    with _lock:
        if faceswap.missing():
            faceswap.download(lambda what: on_stage("load", what) if on_stage is not None else None)
        _note(f"a new expression ({expression}) on {person or 'the biggest face'} in {rgb.size}")
        try:
            heads = [faceswap.face_only(h) for h in faceswap.heads(rgb, rgb, False, person, person, rgb)]
        except faceswap.SwapError as e:
            raise Blocked(str(e)) from e
        if not heads:
            raise Blocked("fotoğrafta yüz bulamadım")
        head = heads[0]
        if not _inpaint()[1] or not _face_id_on(_inpaint()[0]):
            raise Blocked("ifade değiştirmek için yüz modeli gerekiyor; internete bağlıyken bir kez dene, kendiliğinden iner")
        identity = _Identity()
        identity.pipe = _inpaint()[0]  # stays in for the tries below
        box = head.area.getbbox()
        mask = Image.new("RGBA", rgb.size, (0, 0, 0, 255))
        reach = _grown(head.area.convert("L"), round(max(box[2] - box[0], box[3] - box[1]) * EXPRESSION_REACH)) if box else head.area
        mask.putalpha(reach.point(lambda v: 0 if v > 127 else 255))  # transparent = drawn
        wide = box is not None and box[2] - box[0] >= EXPRESSION_POSE_MIN
        outline = None if head.points is None or not wide else [head.points[i] for i in faceswap.OUTLINE]
        strength = EXPRESSION_STRENGTH.get(level, EXPRESSION_STRENGTH[""])
        try:  # glasses the person wears are kept; none drawn on a face without
            wears = faceswap.glasses(rgb, person) is not None
        except Exception as e:  # the face-parts model is not here
            _note(f"glasses not checked: {e}")
            wears = False

        def draw() -> tuple[Image.Image, Image.Image]:
            identity.on()
            return _fill(EXPRESSION_PROMPT + EXPRESSIONS[expression], rgb, mask, strength, side=256,
                         identity=head.who, points=outline, refine=False, pose_scale=EXPRESSION_POSE_SCALE,
                         avoid=EXPRESSION_AVOID + ("" if wears else NO_GLASSES))

        # Like a head drawn again: each drawing another throw of the dice, the most alike kept.
        tries = SPEEDS[speed()]["tries"]
        best, alike = None, -2.0
        try:
            for n in range(tries):
                drawn, _ = _checked(draw, drawn=lambda r: r[1])
                score = faceswap.likeness(drawn, head.who, head.area)
                _note(f"expression drawn, try {n + 1}: alike {score:.2f}")
                if best is None or score > alike:
                    best, alike = drawn, score
        finally:
            identity.off()
        out = best
        if alike < EXPRESSION_ALIKE:  # swapped again only when unlike: the swap flattens the expression
            enlarge = (lambda im: upscale.enlarge4(im, device())) if upscale.available() else None
            try:
                final, last = _swapped(best, rgb, enlarge, False, person, person, passes=1)
                out = faceswap.settle_heads(best, final, last, rgb, [head])
            except faceswap.SwapError:  # the drawn face not found again: kept as drawn
                pass
        faceswap.unload()
        # Faded far into the photo: the edge runs across skin, not round a head (as in a
        # swap), so a short fade (or the seam drawn over) shows as a line round the face.
        area = feathered(head.area.convert("L"), EXPRESSION_FADE)
        out = match_tone(out, rgb, head.area.convert("L"))
        out = Image.composite(out, rgb, area)
        front = faceswap.occluders(rgb, area)
    out = match_grain(out, rgb, area.point(lambda v: 255 if v > 127 else 0))
    out = match_jpeg(out, rgb, area)
    if front is not None:
        out = Image.composite(rgb, out, front)
    return _png(out)


def _grown(area: Image.Image, r: int) -> Image.Image:
    import cv2
    import numpy as np

    return Image.fromarray(cv2.dilate(np.asarray(area.convert("L")), _disc(max(1, r))))


def feathered(area: Image.Image, fade: float) -> Image.Image:
    """`area` (white) shrunk and faded out over `fade` of its size, so what is put in it
    meets the photo gradually and stays inside it."""
    import cv2
    import numpy as np

    box = area.point(lambda v: 255 if v > 127 else 0).getbbox()
    if box is None:
        return area
    r = max(3, round(max(box[2] - box[0], box[3] - box[1]) * fade))
    inner = cv2.erode(np.asarray(area.convert("L")), _disc(r))
    return Image.fromarray(cv2.GaussianBlur(inner, (0, 0), r / 3))


def _clear_head(image: Any, mask: Any) -> Any:
    """The old head, already filled from around it (faceswap.head), drawn again by the
    inpainting model as background, neck and collar before the new head is put on."""
    import numpy as np

    _note("clearing the old head")
    try:
        return np.asarray(_blend_face(Image.fromarray(image), Image.fromarray(mask), CLEAR_PROMPT, 1.0, ""))
    except Blocked:
        pass
    # Hidden: drawn once more over the fill from round it, not from nothing, so the model is
    # asked for less (the checker is the same and decides again). Some of the old head can stay.
    _note(f"the cleared head was hidden; cleared again at {CLEAR_AGAIN_STRENGTH}")
    try:
        out = np.asarray(_blend_face(Image.fromarray(image), Image.fromarray(mask), CLEAR_AGAIN_PROMPT,
                                     CLEAR_AGAIN_STRENGTH, ""))
        advice.append("Eski kafanın yeri ilk denemede çizdirilemedi (modelin güvenlik filtresi); daha hafif "
                      "çizildi, yeni kafanın kenarında eski kafadan bir parça kalmış olabilir. Öyleyse “yüzümü koy” "
                      "ile yüz değiştirmeyi dene.")
        return out
    except Blocked:
        # With the old head gone there is no face to measure the bare skin by (_flagged), so
        # any flag hides the drawing (takım: all three tries). What was hidden is never shown;
        # filled from round it without the model, the neck came out as a striped collar with a
        # blotch beside the head: not a result. The face swap keeps the old head and is drawn.
        raise Blocked("kafa değiştirme bu fotoğrafta olmadı: modelin güvenlik filtresi eski kafanın yerini "
                      "çizdirmedi. “yüzümü koy” ile yüz değiştirmeyi dene; o, bu fotoğraftaki başı korur "
                      "(the model's safety checker hid the cleared head)") from None


def _blend_face(picture: Image.Image, area: Image.Image, prompt: str = SWAP_PROMPT, strength: float | None = None,
                lines: str = "person", seam: bool = False, extra: Image.Image | None = None) -> Image.Image:
    """The last touch over the new face(s) (see SWAP_BLEND); a little wider than the face, so
    the seam is drawn over too. Each face is worked on close up, so it gets the detail of the
    photo around it. seam: only the edge, the middle of the face (eyes, nose, mouth) kept:
    drawn over, a face drifts towards a face the model likes and looks less like the person.
    extra: also drawn over (a side of the face filled from its other side, to join it in)."""
    from PIL import ImageChops, ImageFilter

    strength = SWAP_BLEND if strength is None else strength  # read now: training changes it
    box = area.point(lambda v: 255 if v > 30 else 0).getbbox()
    if box is None:
        return picture
    size = max(box[2] - box[0], box[3] - box[1])
    wide = area.point(lambda v: 255 if v > 30 else 0).filter(ImageFilter.MaxFilter(max(3, (size // 16) | 1)))
    if seam:
        core = area.point(lambda v: 255 if v > 200 else 0).filter(ImageFilter.MinFilter(min(61, max(3, (size // 5) | 1))))
        wide = ImageChops.subtract(wide, core)
    if extra is not None:
        wide = ImageChops.lighter(wide, extra.convert("L").point(lambda v: 255 if v > 40 else 0))
    mask = Image.new("RGBA", picture.size, (0, 0, 0, 255))
    mask.putalpha(wide.point(lambda v: 0 if v else 255))  # transparent = drawn over
    out, _ = _checked(lambda: _fill(prompt, picture, mask, strength, lines, side=max(256, round(size * 2.2))),
                      drawn=lambda r: r[1])
    return out


def keep_texture(sharp: Image.Image, photo: Image.Image) -> Image.Image:
    """The network smooths skin and grain away (an airbrushed look): the photo's own fine
    texture is put back over its crisper edges; at a bigger size, grain like the photo's."""
    import numpy as np
    from PIL import ImageFilter

    a = np.asarray(sharp.convert("RGB"), dtype=np.float32)
    gray = np.asarray(photo.convert("L"), dtype=np.float32)
    texture = gray - np.asarray(photo.convert("L").filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)
    if sharp.size == photo.size:
        a += 0.7 * texture[:, :, None]
    else:
        a += np.random.default_rng(0).normal(0.0, 0.6 * float(texture.std()), a.shape[:2]).astype(np.float32)[:, :, None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def settle(filled: Image.Image, photo: Image.Image, area: Image.Image, keeps: bool = True) -> Image.Image:
    """Makes the drawn part sit in the photo: the same light and colour cast as the photo where
    they meet, the same sharpness (the model draws at 640 px, softer than a phone photo) and
    the same grain. `keeps`: the change keeps what was there, so light and sharpness are
    compared with the photo; otherwise only the grain is matched."""
    if keeps:
        try:
            filled = match_sharpness(match_light(filled, photo, area), photo, area)
        except ImportError:  # OpenCV missing: the grain alone
            pass
    return match_grain(filled, photo, area)


def _disc(r: int) -> Any:
    import cv2

    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def match_light(filled: Image.Image, photo: Image.Image, area: Image.Image) -> Image.Image:
    """Removes a colour cast or a brightness step from the drawn part: along the inside of its
    edge the new picture should continue the photo, so the difference there (in Lab) is taken
    off the whole drawn part (most of it, and never more than a little)."""
    import cv2
    import numpy as np

    inside = np.asarray(area) > 127
    r = max(3, round(min(area.size) * 0.015))
    ring = inside & ~(cv2.erode(inside.astype(np.uint8), _disc(r)) > 0)
    if ring.sum() < 200:
        return filled
    lab_f = cv2.cvtColor(np.asarray(filled.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_p = cv2.cvtColor(np.asarray(photo.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    shift = np.clip(lab_p[ring].mean(axis=0) - lab_f[ring].mean(axis=0), [-20, -10, -10], [20, 10, 10]) * 0.8
    lab_f[inside] += shift
    out = cv2.cvtColor(np.clip(lab_f, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return Image.fromarray(out)


def match_tone(drawn: Image.Image, photo: Image.Image, area: Image.Image) -> Image.Image:
    """The drawn face given the photo face's light and colour: its brightness and colour (Lab
    mean) and contrast (spread) inside `area` brought to the photo's, within limits. A face
    drawn as if under a flash, or with red lips, is put back in the photo's light; the new
    expression (an open mouth, wide eyes) stays."""
    import cv2
    import numpy as np

    inside = np.asarray(area.convert("L")) > 127
    if inside.sum() < 200:
        return drawn
    lab_d = cv2.cvtColor(np.asarray(drawn.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_p = cv2.cvtColor(np.asarray(photo.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    d, p = lab_d[inside], lab_p[inside]
    md, mp = d.mean(axis=0), p.mean(axis=0)
    ratio = np.clip((p.std(axis=0) + 1) / (d.std(axis=0) + 1), 0.6, 1.2)
    shift = np.clip(mp - md, [-30, -12, -12], [30, 12, 12])
    lab_d[inside] = (d - md) * ratio + md + shift
    return Image.fromarray(cv2.cvtColor(np.clip(lab_d, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB))


def match_sharpness(filled: Image.Image, photo: Image.Image, area: Image.Image) -> Image.Image:
    """Sharpens the drawn part (unsharp mask) when it is softer than the photo was there."""
    import cv2
    import numpy as np

    inside = np.asarray(area) > 127
    if inside.sum() < 256:
        return filled

    def detail(img: Image.Image) -> float:
        gray = np.asarray(img.convert("L"), dtype=np.float32)
        return float(cv2.Laplacian(gray, cv2.CV_32F)[inside].std())

    want, have = detail(photo), detail(filled)
    if have <= 0 or have >= want * 0.9:
        return filled
    amount = min(1.0, want / have - 1)
    a = np.asarray(filled.convert("RGB"), dtype=np.float32)
    soft = cv2.GaussianBlur(a, (0, 0), 1.2)
    a[inside] += amount * (a - soft)[inside]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def match_grain(filled: Image.Image, photo: Image.Image, area: Image.Image) -> Image.Image:
    """`filled` with the photo's grain added where it was drawn: what the model draws is
    smoother than a phone photo, which makes it look pasted on (plastic skin). The grain is
    measured just around the area (not hair, clothes and edges far off), and robustly (the
    median), so lines and edges are not taken for grain."""
    import cv2
    import numpy as np
    from PIL import ImageFilter

    inside = np.asarray(area) > 127
    box = area.getbbox()
    if box is None or inside.sum() < 64:
        return filled
    near = cv2.dilate(inside.astype(np.uint8), _disc(max(9, round(0.3 * max(box[2] - box[0], box[3] - box[1]))))) > 0
    outside = near & ~(cv2.dilate(inside.astype(np.uint8), _disc(5)) > 0)
    if outside.sum() < 64:
        return filled

    def grain(img: Image.Image, where: Any) -> float:
        a = np.asarray(img.convert("L"), dtype=np.float32)
        fine = a - np.asarray(img.convert("L").filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)
        return float(np.median(np.abs(fine[where])) * 1.4826)  # the spread of the grain, edges aside

    want, have = grain(photo, outside), grain(filled, inside)
    if want <= have + 0.5:
        return filled
    add = np.random.default_rng(0).normal(0.0, (want * want - have * have) ** 0.5, inside.shape).astype(np.float32)
    a = np.asarray(filled.convert("RGB"), dtype=np.float32) + (add * inside)[:, :, None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def blockiness(img: Image.Image, where: Any) -> float:
    """How much a JPEG's 8 px blocks show inside `where` (a bool array): the step across the
    blocks' edges against the step between other neighbouring pixels; about 1 for a picture
    never saved as a low quality JPEG, more the lower its quality was."""
    import numpy as np

    a = np.asarray(img.convert("L"), dtype=np.float32)
    edges, others = [], []
    for step, inside in ((np.abs(np.diff(a, axis=1)), where[:, 1:] & where[:, :-1]),
                         (np.abs(np.diff(a, axis=0)).T, (where[1:, :] & where[:-1, :]).T)):
        at_edge = (np.arange(step.shape[1]) % 8) == 7  # between pixel 8k-1 and 8k
        edges.append(step[:, at_edge][inside[:, at_edge]])
        others.append(step[:, ~at_edge][inside[:, ~at_edge]])
    edge, other = np.concatenate(edges), np.concatenate(others)
    if edge.size < 64 or other.size < 64:
        return 1.0
    return float(edge.mean() / max(other.mean(), 0.5))


JPEG_SEEN = 1.25  # a photo whose blocks show more than this (blockiness) was a low quality JPEG
JPEG_QUALITIES = (90, 75, 60, 50, 40, 30, 20, 15, 10)


def match_jpeg(filled: Image.Image, photo: Image.Image, area: Image.Image) -> Image.Image:
    """`filled` saved as a JPEG as low in quality as `photo` seems to have been, where it was
    drawn (`area`, white): a clean new face in a meme passed round as JPEGs, its blocks and
    smudges, looks pasted on. Nothing changes for a photo without JPEG blocks."""
    import numpy as np
    from PIL import ImageFilter

    inside = np.asarray(area.convert("L")) > 127
    outside = ~np.asarray(area.convert("L").filter(ImageFilter.MaxFilter(9))).astype(bool)
    if inside.sum() < 256 or outside.sum() < 256:
        return filled
    want = blockiness(photo, outside)
    if want < JPEG_SEEN:
        return filled
    best, gap = None, None
    for quality in JPEG_QUALITIES:
        buf = io.BytesIO()
        filled.convert("RGB").save(buf, "JPEG", quality=quality)
        saved = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        off = abs(blockiness(saved, inside) - want)
        if gap is None or off < gap:
            best, gap = saved, off
    _note(f"the drawn area saved as a JPEG like the photo (blockiness {want:.2f})")
    return Image.composite(best, filled.convert("RGB"), area.convert("L").point(lambda v: 255 if v > 127 else 0))


def fit_prompt(pipe: Any, text: str) -> str:
    """text with whole comma-separated terms dropped from its end until the pipeline's text
    encoder reads all of it (CLIP: 77 tokens): past that the words are cut off without a
    word, often in the middle of a term."""
    tokenizer = getattr(pipe, "tokenizer", None)
    limit = getattr(tokenizer, "model_max_length", None)
    if tokenizer is None or not isinstance(limit, int) or limit > 10000:
        return text
    terms = [t.strip() for t in text.split(",") if t.strip()]
    while len(terms) > 1 and len(tokenizer(", ".join(terms)).input_ids) > limit:
        terms.pop()
    fitted = ", ".join(terms)
    if fitted != ", ".join(t.strip() for t in text.split(",") if t.strip()):
        _note(f"prompt cut to the model's {limit} tokens ({len(terms)} parts kept)")
    return fitted


def _fill_once(pipe: Any, prompt: str, turbo: bool, dedicated: bool, crop: Image.Image, crop_area: Image.Image,
               w: int, h: int, strength: float | None, control: Image.Image | None = None, identity: Any = None,
               scale: float = LINES_SCALE, end: float = LINES_END, avoid: str = "") -> Any:
    from PIL import ImageFilter

    kwargs: dict[str, Any] = {}
    prompt = fit_prompt(pipe, prompt)
    if not turbo:
        # What this fill must not draw first: the model reads 77 tokens, and NEGATIVE with the
        # redraw's avoid ran to 92, so the child face, collar and glasses words were cut off.
        kwargs["negative_prompt"] = fit_prompt(pipe, avoid.lstrip(", ") + ", " + NEGATIVE if avoid else NEGATIVE)
    if identity is not None:
        import torch

        # The adapter's way: the identity, and none (zeros) for the unconditioned half.
        who = torch.from_numpy(identity).reshape(1, 1, 1, -1).to(dtype=pipe.unet.dtype)
        kwargs["ip_adapter_image_embeds"] = [torch.cat([torch.zeros_like(who), who])]
    if control is not None:
        kwargs.update(control_image=control, controlnet_conditioning_scale=scale, control_guidance_end=end)
    with _spent("diffusion"):
        return pipe(
            prompt=prompt,
            image=crop.resize((w, h), Image.LANCZOS),
            # A little wider than painted, so the new part joins the old without a seam.
            mask_image=crop_area.filter(ImageFilter.MaxFilter(9)).resize((w, h), Image.NEAREST),
            width=w,
            height=h,
            strength=strength if strength is not None else 1.0 if dedicated else 0.9 if turbo else 0.99,
            num_inference_steps=int(os.environ.get("LOCAL_INPAINT_STEPS", "") or 0) or (4 if turbo else _speed_steps(20 if dedicated else 25)),
            guidance_scale=0.0 if turbo else 7.5,
            **kwargs,
            **_progress(pipe),
        )


def _hold_checker(pipe: Any) -> None:
    """Takes the safety checker out of the pipeline (after it was placed on the device), so
    _flagged runs it and can look at what was flagged."""
    global _checker
    checker, extractor = getattr(pipe, "safety_checker", None), getattr(pipe, "feature_extractor", None)
    if checker is not None and extractor is not None:
        _checker = (extractor, checker)
        pipe.safety_checker = None


def _unsafe(img: Image.Image) -> bool:
    """The safety checker's verdict on img."""
    import numpy as np
    import torch

    extractor, checker = _checker
    param = next(checker.parameters())
    on = torch.device(device()) if param.device.type == "meta" or hasattr(checker, "_hf_hook") else param.device
    clip = extractor(images=[img], return_tensors="pt").pixel_values.to(on, param.dtype)
    with torch.no_grad():
        _, flags = checker(images=[np.array(img.convert("RGB"))], clip_input=clip)
    return bool(flags[0])


def skin(img: Image.Image) -> Any:
    """True where img looks like skin (a common skin-colour range)."""
    import numpy as np

    ycc = np.asarray(img.convert("YCbCr"), dtype=np.int16)
    y, cb, cr = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    return (y >= 40) & (cr >= 135) & (cr <= 180) & (cb >= 77) & (cb <= 135)


def _faces_in(rgb: Image.Image) -> list[dict[str, Any]]:
    try:
        import faces

        return faces.find(rgb) if faces.available() else []
    except Exception as e:
        _note(f"no face found: {e}")
        return []


def _face_px(rgb: Image.Image) -> float | None:
    """The biggest face's area in pixels, or None."""
    try:
        import faces

        found = faces.find(rgb) if faces.available() else []
    except Exception as e:
        _note(f"no face for the skin check: {e}")
        found = []
    return float(found[0]["w"] * found[0]["h"]) if found else None


def _flagged(result: Any, crop: Image.Image, crop_area: Image.Image, w: int, h: int, face: float | None) -> bool:
    """Whether a fill is to be hidden. The checker often takes bare arms and big muscles for
    nudity; a flagged fill that bares no more skin than the photo (give or take SKIN_FACES
    face-sized areas) is a mistake of the checker and is shown."""
    if _checker is None:
        return _hidden(result)
    drawn = result.images[0]
    if not _unsafe(drawn):
        return False
    if face is None:
        return True
    import numpy as np

    inside = np.asarray(crop_area.resize((w, h), Image.NEAREST)) > 127
    before = int((skin(crop.resize((w, h), Image.LANCZOS)) & inside).sum())
    after = int((skin(drawn) & inside).sum())
    if after - before <= SKIN_FACES * face:
        _note(f"the safety checker flagged a fill with no more bare skin than the photo ({before} -> {after} px); shown")
        return False
    _note(f"the safety checker flagged a fill with more bare skin ({before} -> {after} px, a face is {face:.0f})")
    return True


def _hidden(result: Any) -> bool:
    return any(getattr(result, "nsfw_content_detected", None) or [])


def _refuse_hidden(result: Any) -> None:
    """Raises Blocked for a hidden result (None: already known to be hidden)."""
    if result is None or _hidden(result):
        raise Blocked(
            "modelin güvenlik filtresi sonucu birkaç denemede de gizledi; yeniden dene ya da isteğe "
            "\"tişörtlü\" gibi bir kıyafet ekle (the model's safety checker hid the result)"
        )


def warm_up() -> list[str]:
    """Downloads and loads every model once (for setup_local_ai.py); returns their names.
    One at a time, so the setup needs no more memory than the app."""
    names = []
    with _lock:
        before_request()
        _text2img()
        names.append(gen_model())
        unload()
        _instruct()
        names.append(edit_model())
        unload()
        from diffusers import AutoPipelineForInpainting

        for model in inpaint_models():  # the best one that can be had
            try:
                pipe = _load("inpaint", model, AutoPipelineForInpainting)
                names.append(model)
            except Exception as e:
                _note(f"inpainting model {model} not available: {e}")
                continue
            if _with_lines(pipe) is not None:
                names.append(controlnet_model())
            if _face_id_on(pipe):
                names.append(FACE_ID[0])
                _face_id_off(pipe)
            if _with_pose(pipe) is not None:
                names.append(POSE_MODEL)
            break
        unload()
    try:
        _load_translator()
        names.append(translate_model())
    except Exception as e:  # optional: without it Turkish prompts go untranslated
        _note(f"translation model not available: {e}")
    return names


def memory() -> str:
    """The memory for the log: free RAM, and on a graphics card its free memory and the most
    this process held since the last call (so a log shows which ran out when it froze)."""
    text = f"free RAM {free_ram_gb():.1f} GB"
    if _device != "cuda":
        return text
    try:
        import torch

        free, total = torch.cuda.mem_get_info()
        peak = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        return text + f", graphics card free {free / 2**30:.1f} of {total / 2**30:.1f} GB, peak {peak / 2**30:.1f} GB"
    except Exception:  # the card's memory cannot be read: RAM alone
        return text


def free_ram_gb() -> float:
    """Memory still free in GB, or 0 when it cannot be read."""
    return _ram(free=True)


def total_ram_gb() -> float:
    return _ram(free=False)


def _windows_memory() -> Any | None:
    """Windows' memory figures; None on other systems or when they cannot be read."""
    if os.name != "nt":
        return None
    try:
        import ctypes

        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        return status if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
    except (AttributeError, OSError, ValueError):
        return None


def page_file_gb() -> float | None:
    """Windows' page file (virtual memory on disk) in GB; None where it cannot be read."""
    status = _windows_memory()
    # The commit limit is the memory plus the page file.
    return None if status is None else max(0.0, (status.ullTotalPageFile - status.ullTotalPhys) / 1024**3)


def free_commit_gb() -> float | None:
    """Memory Windows can still promise programs (RAM and page file) in GB; None elsewhere."""
    status = _windows_memory()
    return None if status is None else status.ullAvailPageFile / 1024**3


if os.name == "nt":
    import ctypes as _ctypes

    class _MemoryStatus(_ctypes.Structure):
        _fields_ = [("dwLength", _ctypes.c_ulong), ("dwMemoryLoad", _ctypes.c_ulong),
                    ("ullTotalPhys", _ctypes.c_ulonglong), ("ullAvailPhys", _ctypes.c_ulonglong),
                    ("ullTotalPageFile", _ctypes.c_ulonglong), ("ullAvailPageFile", _ctypes.c_ulonglong),
                    ("ullTotalVirtual", _ctypes.c_ulonglong), ("ullAvailVirtual", _ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", _ctypes.c_ulonglong)]


def _ram(free: bool) -> float:
    """The computer's memory in GB, or 0 when it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes

            status = _MemoryStatus()
            status.dwLength = ctypes.sizeof(_MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return (status.ullAvailPhys if free else status.ullTotalPhys) / 1024**3
            return 0.0
        pages = os.sysconf("SC_AVPHYS_PAGES" if free else "SC_PHYS_PAGES")
        return os.sysconf("SC_PAGE_SIZE") * pages / 1024**3
    except (AttributeError, OSError, ValueError):
        return 0.0


def unload() -> None:
    global _checker
    _pipes.clear()
    _carried.clear()
    _checker = None  # otherwise its ~0.6 GB weights survive every model switch
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
