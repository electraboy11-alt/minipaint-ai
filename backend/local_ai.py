"""Image generation and editing on this computer, without OpenAI (AI_PROVIDER=local).

The models run with Hugging Face diffusers on the NVIDIA graphics card when there is one
(CUDA), on Apple silicon (MPS), or else on the processor (slow). They are downloaded once,
by setup_local_ai.py or on the first request, into the Hugging Face cache in the user's
home folder; after that no internet connection is needed.

- generate: a text-to-image model (LOCAL_GEN_MODEL; sdxl-turbo on a graphics card,
  sd-turbo on the processor).
- edit without a mask ("make it winter"): an instruction-following editor
  (LOCAL_EDIT_MODEL, instruct-pix2pix).
- edit with a mask (alpha 0 = area to change): inpainting with the generation model's
  weights, so it needs no extra download.

The packages (torch, diffusers, ...) are optional: without them `available()` is False and
the backend reports that instead of failing at import.
"""

from __future__ import annotations

import gc
import importlib.util
import io
import os
import threading
from typing import Any

from PIL import Image

_lock = threading.Lock()
_pipes: dict[str, Any] = {}


_device: str | None = None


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


def gen_model() -> str:
    default = "stabilityai/sd-turbo" if device() == "cpu" else "stabilityai/sdxl-turbo"
    return os.environ.get("LOCAL_GEN_MODEL", "").strip() or default


def edit_model() -> str:
    return os.environ.get("LOCAL_EDIT_MODEL", "").strip() or "timbrooks/instruct-pix2pix"


def describe() -> dict[str, Any]:
    """What /api/health shows about the local models."""
    if not available():
        return {"ready": False, "device": None, "model": None}
    # Until prepare() has finished, the device (and so the default model) is not known yet.
    model = os.environ.get("LOCAL_GEN_MODEL", "").strip() or (gen_model() if _device else None)
    return {"ready": True, "device": _device, "model": model}


def _is_turbo(model: str) -> bool:
    return "turbo" in model.lower()


def _load(kind: str, model: str, loader: Any) -> Any:
    """A pipeline, loaded once; from the cache when it is there, else downloaded."""
    key = f"{kind}:{model}"
    if key in _pipes:
        return _pipes[key]
    import torch

    dev = device()
    dtype = torch.float16 if dev in ("cuda", "mps") else torch.float32
    pipe = None
    errors: list[str] = []
    # The cache first, so no internet is needed once the model is here; fp16 files are half
    # the download, but not every model has them.
    for local_only in (True, False):
        for variant in (("fp16", None) if dtype == torch.float16 else (None,)):
            try:
                pipe = loader.from_pretrained(model, dtype=dtype, variant=variant, local_files_only=local_only)
                break
            except Exception as e:  # not cached, or no such variant
                errors.append(f"{type(e).__name__}: {e}")
        if pipe is not None:
            break
    if pipe is None:
        raise RuntimeError(f"model {model} could not be loaded: {errors[-1] if errors else 'unknown error'}")
    _place(pipe, dev)
    pipe.set_progress_bar_config(disable=True)
    _pipes[key] = pipe
    return pipe


def _place(pipe: Any, dev: str) -> None:
    if dev == "cuda":
        import torch

        # Laptop cards often have 4-8 GB: keep only the running part of the model on the card.
        if torch.cuda.get_device_properties(0).total_memory < 12 * 1024**3:
            pipe.enable_model_cpu_offload()
            return
    pipe.to(dev)


def _text2img() -> Any:
    from diffusers import AutoPipelineForText2Image

    return _load("text2img", gen_model(), AutoPipelineForText2Image)


def _inpaint() -> Any:
    key = f"inpaint:{gen_model()}"
    if key not in _pipes:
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
        return default_turbo if _is_turbo(gen_model()) else default_other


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


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generate(prompt: str, api_size: str) -> bytes:
    with _lock:
        pipe = _text2img()
        w, h = size_for(api_size if api_size != "auto" else "1024x1024", 512 if _is_turbo(gen_model()) else 768)
        turbo = _is_turbo(gen_model())
        out = pipe(
            prompt=prompt,
            width=w,
            height=h,
            num_inference_steps=_steps(1, 25),
            guidance_scale=0.0 if turbo else 7.0,
        ).images[0]
        return _png(out)


def edit(prompt: str, image: Image.Image, mask: Image.Image | None) -> bytes:
    """The edited picture, at the size it came in."""
    original_size = image.size
    rgb = image.convert("RGB")
    # The processor is many times slower than a graphics card: work on a smaller picture there.
    w, h = work_size(*original_size, long_side=512 if device() == "cpu" else 768)
    with _lock:
        if mask is None:
            pipe = _instruct()
            out = pipe(
                prompt=prompt,
                image=rgb.resize((w, h), Image.LANCZOS),
                num_inference_steps=int(os.environ.get("LOCAL_EDIT_STEPS", "20") or 20),
                image_guidance_scale=1.5,
                guidance_scale=7.5,
            ).images[0]
        else:
            # diffusers repaints white mask pixels; ours marks them with alpha 0.
            alpha = mask.convert("RGBA").getchannel("A")
            repaint = alpha.point(lambda a: 255 if a == 0 else 0).resize((w, h), Image.NEAREST)
            pipe = _inpaint()
            turbo = _is_turbo(gen_model())
            out = pipe(
                prompt=prompt,
                image=rgb.resize((w, h), Image.LANCZOS),
                mask_image=repaint,
                width=w,
                height=h,
                strength=0.9 if turbo else 0.99,
                num_inference_steps=_steps(4, 30),
                guidance_scale=0.0 if turbo else 7.0,
            ).images[0]
        return _png(out.resize(original_size, Image.LANCZOS))


def warm_up() -> list[str]:
    """Downloads and loads every model once (for setup_local_ai.py); returns their names."""
    names = []
    with _lock:
        _text2img()
        names.append(gen_model())
        _instruct()
        names.append(edit_model())
    unload()
    return names


def unload() -> None:
    _pipes.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
