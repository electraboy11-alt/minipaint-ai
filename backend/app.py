"""Small backend that makes and edits images for the editor, with the OpenAI Images API or,
with AI_PROVIDER=local in backend/.env, with models running on this computer (local_ai.py).

The API key is read from the environment (backend/.env) and never leaves this process:
the browser only sends images, masks and prompts here and gets PNG images back.

Endpoints
- GET  /api/health    the provider, whether it is ready (key set / packages installed), model
- POST /api/generate  JSON {"prompt", "size"?}            -> {"image": base64 PNG}
- POST /api/edit      form: image (PNG), mask (PNG)?, prompt, size? -> {"image": base64 PNG}

It also serves the pages (meme.html, the editor's index.html and the folders they load), so
one process runs the whole app at http://localhost:8787/. Only those files are served; the
rest of the repository, backend/.env above all, is not.

In a mask, fully transparent pixels (alpha 0) mark the area to change. The model treats the
mask as guidance, so the editor should put the result on a new layer and restore the
pixels outside the mask from the original.
"""

from __future__ import annotations

import base64
import io
import os
from typing import Any, Callable

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

import local_ai

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

MODEL = os.environ.get("OPENAI_IMAGE_MODEL", "chatgpt-image-latest")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_PROMPT_CHARS = 4000
SIZES = {"auto", "1024x1024", "1536x1024", "1024x1536"}
ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:8080").split(",") if o.strip()]


def default_client() -> Any:
    """The OpenAI client, or a 503 when no key is set (nothing is faked)."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise HTTPException(503, "OPENAI_API_KEY is not set in backend/.env")
    from openai import OpenAI

    return OpenAI(api_key=key)


app = FastAPI(title="miniPaint AI backend")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["*"])
# Tests replace this to avoid real (paid) calls.
app.state.client_factory: Callable[[], Any] = default_client
# The on-this-computer models; tests replace it as well.
app.state.local = local_ai
if os.environ.get("AI_PROVIDER", "").strip().lower() == "local":
    local_ai.prepare()


def provider() -> str:
    return "local" if os.environ.get("AI_PROVIDER", "").strip().lower() == "local" else "openai"


def local_engine() -> Any:
    engine = app.state.local
    if not engine.available():
        raise HTTPException(
            503,
            "Yerel yapay zekâ paketleri kurulu değil: Yerel-Yapay-Zeka-Kur dosyasını çalıştır "
            "(local AI packages are not installed; run setup_local_ai.py)",
        )
    return engine


def local_call(fn: Callable[[], bytes]) -> dict[str, str]:
    """Runs a local model, turning its failure into a 502 with a readable cause."""
    try:
        data = fn()
    except HTTPException:
        raise
    except Exception as e:
        text = f"{type(e).__name__}: {e}"
        if "out of memory" in text.lower():
            text = "ekran kartının belleği yetmedi; daha küçük bir resim dene ya da diğer programları kapat (" + text + ")"
        raise HTTPException(502, f"local model error: {text}") from e
    return {"image": base64.b64encode(data).decode("ascii")}


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    size: str = "auto"


def check_prompt(prompt: str) -> str:
    prompt = prompt.strip()
    if not prompt:
        raise HTTPException(422, "prompt is empty")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise HTTPException(422, f"prompt is longer than {MAX_PROMPT_CHARS} characters")
    return prompt


def check_size(size: str) -> str:
    if size not in SIZES:
        raise HTTPException(422, f"size must be one of {sorted(SIZES)}")
    return size


async def read_png(upload: UploadFile, what: str) -> tuple[bytes, tuple[int, int], Image.Image]:
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{what} is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        img = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise HTTPException(422, f"{what} is not a readable image") from e
    if img.format != "PNG":
        raise HTTPException(422, f"{what} must be a PNG")
    return data, img.size, img


def first_image(result: Any) -> dict[str, str]:
    data = getattr(result, "data", None) or []
    b64 = getattr(data[0], "b64_json", None) if data else None
    if not b64:
        raise HTTPException(502, "the image service returned no image")
    return {"image": b64}


def call(fn: Callable[[], Any]) -> Any:
    """Runs an API call, turning its failure into a 502 with the service's message."""
    try:
        return fn()
    except HTTPException:
        raise
    except Exception as e:  # the SDK raises many error types; report them, don't crash
        raise HTTPException(502, f"image service error: {e}") from e


@app.get("/api/health")
def health() -> dict[str, Any]:
    key = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    if provider() == "local":
        info = app.state.local.describe()
        return {"ok": True, "provider": "local", "ready": info["ready"], "device": info["device"], "model": info["model"], "key_configured": key}
    return {"ok": True, "provider": "openai", "ready": key, "model": MODEL, "key_configured": key}


@app.post("/api/generate")
def generate(req: GenerateRequest) -> dict[str, str]:
    prompt, size = check_prompt(req.prompt), check_size(req.size)
    if provider() == "local":
        engine = local_engine()
        return local_call(lambda: engine.generate(prompt, size))
    client = app.state.client_factory()
    return first_image(call(lambda: client.images.generate(model=MODEL, prompt=prompt, size=size, n=1)))


@app.post("/api/edit")
async def edit(
    prompt: str = Form(...),
    image: UploadFile = File(...),
    mask: UploadFile | None = File(None),
    size: str = Form("auto"),
) -> dict[str, str]:
    prompt, size = check_prompt(prompt), check_size(size)
    image_bytes, image_size, image_img = await read_png(image, "image")
    kwargs: dict[str, Any] = {"model": MODEL, "prompt": prompt, "size": size, "n": 1}
    mask_img = None
    if mask is not None:
        mask_bytes, mask_size, mask_img = await read_png(mask, "mask")
        if mask_size != image_size:
            raise HTTPException(422, f"mask is {mask_size[0]}x{mask_size[1]} but image is {image_size[0]}x{image_size[1]}")
        if "A" not in mask_img.getbands():
            raise HTTPException(422, "mask needs an alpha channel (transparent = area to edit)")
        kwargs["mask"] = ("mask.png", mask_bytes, "image/png")
    if provider() == "local":
        engine = local_engine()
        return await run_in_threadpool(local_call, lambda: engine.edit(prompt, image_img, mask_img))
    kwargs["image"] = ("image.png", image_bytes, "image/png")
    client = app.state.client_factory()
    return first_image(call(lambda: client.images.edit(**kwargs)))


# --- The pages -------------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGES = {"index.html", "meme.html", "service-worker.js"}
FOLDERS = {"/dist": "dist", "/images": "images", "/src/meme-app": "src/meme-app", "/src/js/libs": "src/js/libs"}


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse("/meme.html")


@app.get("/{name}", include_in_schema=False)
def page(name: str) -> FileResponse:
    if name not in PAGES:
        raise HTTPException(404, "not found")
    return FileResponse(os.path.join(ROOT, name))


for url, folder in FOLDERS.items():
    path = os.path.join(ROOT, folder)
    if os.path.isdir(path):
        app.mount(url, StaticFiles(directory=path), name=folder)
