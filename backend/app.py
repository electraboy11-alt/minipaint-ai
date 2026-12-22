"""Small backend that makes and edits images for the editor with models running on this
computer (local_ai.py, in a worker process of its own through local_client.py, so a crash
there leaves the app up). No photo, and nothing made from one, is sent to any outside service:
the only outside call is the brain's (brain.py), and it sends text only.

Keys are read from the environment (backend/.env) and never leave this process.

Endpoints
- GET  /api/health    whether the models on this computer are ready (packages installed), model
- POST /api/generate  JSON {"prompt", "size"?}            -> {"image": base64 PNG}
- POST /api/edit      form: image (PNG), mask (PNG)?, prompt, size?, strength?, lines? person|photo|figure, keep_print?
                      -> {"image": base64 PNG}
- POST /api/sharpen   form: image (PNG) -> {"image": base64 PNG}, sharper
- POST /api/hair-fix  form: image (PNG) -> {"image": base64 PNG, "advice": [...]}, the hair's rough edge cleaned
- POST /api/swap      form: image (PNG), face (PNG), everyone?, mode? swap|paste|head, more_faces?, hair?, hair_photo?,
                      edit_prompt?, keep_hair? -> {"image": base64 PNG, "advice"?: [...], "prompt_used"?, "checks"?}, the face put on;
                      checks: how alike the new face is (faceswap.verdict)
- POST /api/look      form: image (PNG) -> {"width", "height", "light", "jpeg", "faces": [...], "more_faces"}: the
                      photo measured here (photo_facts.py), sent to the brain as text, never the photo
- POST /api/expression  form: image (PNG), expression (sleepy, surprised, ...), person?, level? less|more
                      -> {"image": base64 PNG}, the face with another expression
- POST /api/effect    form: image (PNG), effect (a look: deep_fried, vhs, ... or side_by_side, stack,
                      border, ratio), strength? 1-10, other (PNG, for side_by_side/stack), other_first?,
                      labels? (JSON list), colour?, ratio? -> {"image": base64 PNG}; no AI model
- GET  /api/recipes   the recipes (the app's and the user's own); POST /api/recipes JSON {"name",
                      "steps", "aliases"?, "mode"?} saves one (a name kept already: 409, as for tools); DELETE /api/recipes/{id} deletes one of the user's
- GET  /api/tools     the tools the brain made (drawops.py: drawing ops, never code); POST /api/tools
                      JSON {"name", "description"?, "params"?, "ops", "mode"?} saves one (a name kept already:
                      409 {"message", "id", "name"} and nothing saved; again with mode "update" that one is
                      replaced, its version one up, with "new" the new one is "name-2"); DELETE /api/tools/{id}
- POST /api/tool      form: image (PNG), name, args? (JSON object of the tool's params), who?, tool? (JSON of a
                      tool the brain made for this request, not saved; checked like a saved one)
                      -> {"image": base64 PNG}: the tool run on the image; no AI model
- POST /api/exam      starts the brain's exam (exam.py, exam.json; ?ab=true: each request planned with both
                      brain.SAMPLINGS, to compare them); GET /api/exam follows it
                      -> {"running", "done", "of", "error", "report", "text"} (the last report)
- POST /api/tune      form: mode (swap|expression), trials, images[] (PNG), targets[]?, face?, more[]?,
                      expression?, level?, person? -> starts training (tuning.py); GET /api/tune
                      follows it; POST /api/tune/choose JSON {"mode", "index"} keeps a result
- GET  /api/cage      {"ready", "version", "running", "error", "done", "total"} of the Python cage
                      (cage.py); POST /api/cage/setup downloads it once; /cage/ serves its page
- GET  /api/update    installed and newest version; POST /api/update installs it and restarts;
                      POST /api/update/token saves the GitHub token for that (backend/.env)
- POST /api/brain     JSON {"message", "context"?, "history"?} -> {"reply", "steps", "question"}: the
                      request planned as steps of the app's tools by Gemini (brain.py; only text is sent: JSON
                      only, pictures pasted into text taken out, Gemini's address only)
- GET  /api/brain     {"configured", "enabled", "model", "today", "paused"} (never the key; paused:
                      {"scope", "seconds"} while a free limit is waited out);
                      POST /api/brain/settings saves the key, model, on/off (backend/.env)
- POST /api/local-setup  start setup_local_ai.py (in its own window on Windows)
- GET  /api/local-setup  {"running", "returncode"} of that setup
- POST /api/cancel       stop the picture or training being made on this computer
- POST /api/reference/fetch  JSON {"url"} -> {"image": base64 PNG}: the one reference picture the
                      user asked for (a direct picture link, or a YouTube video's thumbnail),
                      guarded (meme_reference.py); kept nowhere here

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
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from functools import partial
from urllib.parse import urlparse
from typing import Any, Callable

from dotenv import dotenv_values, load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

import brain
import cage
import disk
import drawops
import effects
import erase
import exam
import faces
import faceswap
import local_ai
import meme_reference
import photo_facts
import local_client
import recipes
import store
import tuning
import updater

HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(HERE, ".env"))

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_PROMPT_CHARS = 4000
SIZES = {"auto", "1024x1024", "1536x1024", "1024x1536"}
ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:8080").split(",") if o.strip()]


# The answer to a request the user stopped; the page matches it (src/meme-app/ended.js) and
# shows a note, not an error.
CANCELLED = "işlem iptal edildi"

app = FastAPI(title="miniPaint AI backend")


class CodedError(HTTPException):
    """An HTTPException whose answer also says what went wrong as a code and what the page can
    offer the user to do about it (error_code); "detail" stays the words shown."""

    def __init__(self, status: int, detail: str, code: str, action: str) -> None:
        super().__init__(status, detail)
        self.code, self.action = code, action


@app.exception_handler(CodedError)
async def coded(request: Request, e: CodedError) -> Any:
    from fastapi.responses import JSONResponse

    return JSONResponse({"detail": e.detail, "code": e.code, "action": e.action}, status_code=e.status_code)


def error_code(text: str, blocked: bool = False, cancelled: bool = False) -> tuple[str, str]:
    """(code, action) for a local model's failure: the action is the one step the page offers
    under the error (src/meme-app/ended.js fixFor): "speed_fast" (a lighter speed), "retry"
    (the same request again) or "none"."""
    low = text.lower()
    if cancelled:
        return "CANCELLED", "none"
    if blocked:
        return "SAFETY_BLOCKED", "retry"  # the safety checker hid one drawing; another may pass
    if "out of memory" in low or "belleği yetmedi" in low:
        return "CUDA_OOM", "speed_fast"
    if "indirilemedi" in low:
        return "MODEL_DOWNLOAD_FAILED", "retry"
    return "LOCAL_ERROR", "none"


@app.exception_handler(Exception)
async def unexpected(request: Request, e: Exception) -> Any:
    """A failure nothing else caught: its kind and words go to the page (shown to the user,
    who can send them on) and its trace to the console, instead of a bare "HTTP 500". Saved
    keys are taken out of the words."""
    from fastapi.responses import JSONResponse

    traceback.print_exception(type(e), e, e.__traceback__)
    import re

    words = f"{type(e).__name__}: {e}"
    names = ("GEMINI_API_KEY", "OPENAI_API_KEY", "UPDATE_TOKEN")
    secrets = [os.environ.get(n) for n in names]
    try:
        saved = dotenv_values(app.state.env_path or os.path.join(HERE, ".env"))
        secrets += [saved.get(n) for n in names]
    except Exception:  # an unreadable .env: the patterns below still apply
        pass
    for secret in secrets:
        if secret and len(secret) >= 8:
            words = words.replace(secret, "***")
    # Anything shaped like a key or a token, wherever it came from.
    words = re.sub(r"(AIza|AQ\.|sk-|ghp_|github_pat_)[A-Za-z0-9_.\-]{8,}", "***", words)[:300]
    return JSONResponse({"detail": "beklenmedik hata (" + words + ")"}, status_code=500)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])


@app.middleware("http")
async def no_cage_requests(request: Request, call_next: Callable[[Request], Any]) -> Any:
    """A page with no origin (the Python cage, cage.py, or any sandboxed page) gets only the
    Pyodide files: never the API, the settings or the app's pages."""
    if request.headers.get("origin") == "null" and not request.url.path.startswith("/cage/pyodide/"):
        from fastapi.responses import JSONResponse

        return JSONResponse({"detail": "not from a page without an origin"}, status_code=403)
    return await call_next(request)


@app.middleware("http")
async def brain_takes_json_only(request: Request, call_next: Callable[[Request], Any]) -> Any:
    """The brain's requests are JSON text only: a form or a file (a photo) is refused before
    it is read, and what was sent is not echoed back."""
    if (request.method == "POST" and request.url.path == "/api/brain"
            and request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json"):
        from fastapi.responses import JSONResponse

        return JSONResponse({"detail": "beyne yalnızca JSON yazı gönderilir, dosya ya da fotoğraf değil"}, status_code=422)
    return await call_next(request)


@app.middleware("http")
async def no_stale_pages(request: Request, call_next: Callable[[Request], Any]) -> Any:
    """The browser must check for a newer page and script on every load, or after an update
    it keeps running the old ones from its cache."""
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response
# The on-this-computer models; tests replace it as well.
app.state.local = local_client
app.state.env_path = os.path.join(HERE, ".env")
# How the setup is started; tests replace it.
app.state.popen = subprocess.Popen
app.state.startfile = getattr(os, "startfile", None)
app.state.setup = None
local_client.prepare()


def provider() -> str:
    """Always local: images are made only on this computer. An old AI_PROVIDER=openai in
    backend/.env changes nothing, so a photo can never reach OpenAI."""
    return "local"


def local_engine() -> Any:
    engine = app.state.local
    if not engine.available():
        raise HTTPException(
            503,
            "Yerel yapay zekâ paketleri kurulu değil: Yerel-Yapay-Zeka-Kur dosyasını çalıştır "
            "(local AI packages are not installed; run setup_local_ai.py)",
        )
    return engine


def local_call(fn: Callable[[], Any]) -> dict[str, Any]:
    """Runs a local model, turning its failure into a 502 with a readable cause. The engine
    returns the PNG, or the PNG and the prompt it actually used (translated to English)."""
    used, advice, checks = None, None, None
    try:
        data = fn()
        if isinstance(data, tuple):
            data, used, *rest = data
            advice = rest[0] if rest else None
            checks = rest[1] if len(rest) > 1 else None
    except HTTPException:
        raise
    except Exception as e:
        text = f"{type(e).__name__}: {e}"
        # Refused for a reason the user can act on (from the worker: "Blocked: ..."): just that.
        if type(e).__name__ == "Cancelled":  # the user stopped it (local_client.cancel): not a model error
            raise CodedError(409, CANCELLED, *error_code(text, cancelled=True)) from e
        if isinstance(e, local_ai.Blocked) or str(e).startswith("Blocked: "):
            raise CodedError(422, str(e).removeprefix("Blocked: "), *error_code(text, blocked=True)) from e
        code = error_code(text)
        if "out of memory" in text.lower():
            text = "ekran kartının belleği yetmedi; daha küçük bir resim dene ya da diğer programları kapat (" + text + ")"
        raise CodedError(502, f"local model error: {text}", *code) from e
    answer = {"image": base64.b64encode(data).decode("ascii")}
    if used:
        answer["prompt_used"] = used
    if advice:
        answer["advice"] = list(advice)
    if checks:
        answer["checks"] = dict(checks)
    return answer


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


@app.get("/api/health")
def health() -> dict[str, Any]:
    info = app.state.local.describe()
    memory = {"ram_gb": round(local_ai.total_ram_gb(), 1), "page_file_gb": local_ai.page_file_gb()}
    return {"ok": True, "provider": "local", "ready": info["ready"], "device": info["device"], "model": info["model"],
            "card": info.get("card"), "version": updater.current(), **memory}


@app.post("/api/generate")
def generate(req: GenerateRequest) -> dict[str, str]:
    prompt, size = check_prompt(req.prompt), check_size(req.size)
    engine = local_engine()
    return local_call(lambda: engine.generate(prompt, size))


@app.post("/api/edit")
async def edit(
    prompt: str = Form(...),
    image: UploadFile = File(...),
    mask: UploadFile | None = File(None),
    size: str = Form("auto"),
    strength: float | None = Form(None),
    keep_lines: bool = Form(False),
    lines: str = Form(""),
    keep_print: bool = Form(False),
) -> dict[str, str]:
    prompt, size = check_prompt(prompt), check_size(size)
    _, image_size, image_img = await read_png(image, "image")
    mask_img = None
    if mask is not None:
        _, mask_size, mask_img = await read_png(mask, "mask")
        if mask_size != image_size:
            raise HTTPException(422, f"mask is {mask_size[0]}x{mask_size[1]} but image is {image_size[0]}x{image_size[1]}")
        if "A" not in mask_img.getbands():
            raise HTTPException(422, "mask needs an alpha channel (transparent = area to edit)")
    engine = local_engine()
    # keep_lines (older pages) is "person"; lines names the mode (local_ai.LINE_MODES).
    line_mode: bool | str = lines if lines in local_ai.LINE_MODES else "person" if keep_lines else False
    if strength is not None and not 0.3 <= strength <= 1.0:
        raise HTTPException(422, "strength must be between 0.3 and 1.0")
    return await run_in_threadpool(local_call, lambda: engine.edit(prompt, image_img, mask_img, strength, line_mode, keep_print))


@app.post("/api/sharpen")
async def sharpen(image: UploadFile = File(...)) -> dict[str, str]:
    """The picture made sharper on this computer by a super-resolution network (twice as big
    when it is small)."""
    _, _, img = await read_png(image, "image")
    engine = local_engine()
    return await run_in_threadpool(local_call, lambda: engine.sharpen(img))


@app.post("/api/hair-fix")
async def hair_fix(image: UploadFile = File(...)) -> dict[str, Any]:
    """Saçı düzelt: the light line round the hair and loose specks of it taken away, its edge
    softened (no model draws; the hair is found by the face parser). "advice" says what was done."""
    _, _, img = await read_png(image, "image")
    engine = local_engine()
    return await run_in_threadpool(local_call, lambda: engine.hair_fix(img))


@app.post("/api/meaning")
async def meaning_of(request: Request, text: str = Form(...)) -> dict[str, Any]:
    """A request the page's word rules don't understand, matched by meaning on this computer
    (meaning.py): {"match": {"route", "say", "score"}} or {"match": null}. Never an error: when
    it can't be done the request just goes on as before."""
    check_own_origin(request)
    if not app.state.local.available() or len(text) > MAX_PROMPT_CHARS:
        return {"match": None}
    try:
        return {"match": await run_in_threadpool(app.state.local.meaning, text)}
    except Exception as e:
        local_ai._note(f"meaning: {type(e).__name__}: {e}")
        return {"match": None}


@app.post("/api/erase")
async def erase_part(request: Request, image: UploadFile = File(...), mask: UploadFile | None = File(None),
                     where: str = Form("all")) -> dict[str, str]:
    """A part of the photo taken away and filled in as if it had never been there (erase.py):
    the painted part of mask (transparent = erase, as for /api/edit), or with no mask the meme
    caption found at the top, the bottom or anywhere."""
    check_own_origin(request)
    if where not in erase.WHERE:
        raise HTTPException(422, "where must be top, bottom or all")
    _, image_size, img = await read_png(image, "image")
    mask_img = None
    if mask is not None:
        _, mask_size, mask_img = await read_png(mask, "mask")
        if mask_size != image_size:
            raise HTTPException(422, f"mask is {mask_size[0]}x{mask_size[1]} but image is {image_size[0]}x{image_size[1]}")
        if "A" not in mask_img.getbands():
            raise HTTPException(422, "mask needs an alpha channel (transparent = area to erase)")
    engine = local_engine()
    return await run_in_threadpool(local_call, lambda: engine.erase(img, mask_img, where))


@app.post("/api/expression")
async def expression(image: UploadFile = File(...), expression: str = Form(...), person: str = Form(""),
                     level: str = Form("")) -> dict[str, Any]:
    """image with a face (the biggest, or the one at `person`) given another expression
    (local_ai.EXPRESSIONS: sleepy, surprised, angry, ...), the person kept; level "less" or
    "more"."""
    if expression not in local_ai.EXPRESSIONS:
        raise HTTPException(422, "expression must be one of " + ", ".join(local_ai.EXPRESSIONS))
    if person not in faceswap.PLACES:
        raise HTTPException(422, "person must be left, middle, right or 1..10")
    if level not in local_ai.EXPRESSION_STRENGTH:
        raise HTTPException(422, "level must be less, more or empty")
    _, _, img = await read_png(image, "image")
    engine = local_engine()
    return await run_in_threadpool(local_call, lambda: engine.express(img, expression, person or None, level))


@app.post("/api/swap")
async def swap(image: UploadFile = File(...), face: UploadFile | None = File(None), everyone: bool = Form(False),
               mode: str = Form("swap"), person: str = Form(""), source_person: str = Form(""),
               both: bool = Form(False), adjust_x: float = Form(0.0), adjust_y: float = Form(0.0),
               adjust_scale: float = Form(1.0), adjust_angle: float = Form(0.0),
               preview: bool = Form(False), more_faces: list[UploadFile] | None = File(None),
               hair: str = Form(""), hair_photo: UploadFile | None = File(None),
               edit_prompt: str = Form(""), keep_hair: bool = Form(False)) -> dict[str, Any]:
    """image with the face of the person in `face` put on its biggest face (on every face with
    `everyone`), on this computer (see local_ai.swap). mode "swap": their identity drawn into
    this face; "paste": their face itself; "head": their head, hair and face. person /
    source_person: which face is changed and which taken ("left", "middle", "right", "1".."10");
    without `face` it is taken from image itself; both: two faces in image trade places.
    adjust_*: the user's own fit of the new head (mode "head", see faceswap.ADJUST); preview:
    quickly, nothing drawn by a model. more_faces: other photos of the same person (at most
    faceswap.MORE_PHOTOS, mode "swap"); hair: their hair ("style:colour", local_ai.HAIR);
    hair_photo: a photo whose hair goes on the new head (mode "swap", faceswap.put_hair).
    edit_prompt: what the new head should look like, in the user's words ("doğal cilt dokusu");
    added to the model's own prompt, never in place of it, and not used by paste or the preview,
    which draw nothing. keep_hair (mode "swap"): the hair in image stays, only the face is
    the person's ("saçım kalsın", faceswap.keep_photo_hair). The answer's "advice" says what would make a better
    result; "prompt_used" what the model was told (in English), when edit_prompt was used."""
    if mode not in local_ai.SWAP_MODES:
        raise HTTPException(422, "mode must be swap, paste or head")
    if person not in faceswap.PLACES or source_person not in faceswap.PLACES:
        raise HTTPException(422, "person must be left, middle, right or 1..10")
    if not local_ai.hair_ok(hair):
        raise HTTPException(422, "hair must be style:colour from the app's choices")
    edit_prompt = " ".join(edit_prompt.split())
    if len(edit_prompt) > local_ai.EDIT_PROMPT_MAX:
        raise HTTPException(422, f"edit_prompt is longer than {local_ai.EDIT_PROMPT_MAX} characters")
    if mode == "paste" or preview:
        edit_prompt = ""  # nothing is drawn by a model there
    if more_faces and len(more_faces) > faceswap.MORE_PHOTOS:
        raise HTTPException(422, f"at most {faceswap.MORE_PHOTOS} more face photos")
    adjust = {"x": adjust_x, "y": adjust_y, "scale": adjust_scale, "angle": adjust_angle}
    if any(not low <= adjust[k] <= high for k, (low, high) in faceswap.ADJUST.items()):
        raise HTTPException(422, "adjust is out of range")
    if adjust == {"x": 0.0, "y": 0.0, "scale": 1.0, "angle": 0.0}:
        adjust = None
    _, _, img = await read_png(image, "image")
    face_img = None
    if face is not None:
        _, _, face_img = await read_png(face, "face")
    elif not (both or source_person):
        raise HTTPException(422, "face is needed (or source_person, a face in image)")
    more = [(await read_png(m, "more_faces"))[2] for m in more_faces or []]
    hair_img = (await read_png(hair_photo, "hair_photo"))[2] if hair_photo is not None else None
    engine = local_engine()
    return await run_in_threadpool(local_call, lambda: engine.swap(img, face_img, everyone, mode, person or None,
                                                                   source_person or None, both, adjust, preview,
                                                                   more, hair, hair_img, edit_prompt, keep_hair))


@app.get("/api/speed")
def get_speed() -> dict[str, Any]:
    """The speed chosen for the local AI (superfast, fast, balanced, quality) and the choices."""
    return {"speed": local_ai.speed(), "choices": list(local_ai.SPEEDS)}


@app.post("/api/speed")
def post_speed(request: Request, speed: str = Form(...)) -> dict[str, Any]:
    """Chooses how fast against how good the local AI draws (from the app's own page only)."""
    check_own_origin(request)
    if speed not in local_ai.SPEEDS:
        raise HTTPException(422, "speed must be superfast, fast, balanced or quality")
    try:
        local_ai.set_speed(speed)
    except OSError as e:
        raise HTTPException(500, f"ayar kaydedilemedi: {e}") from e
    return get_speed()


@app.get("/api/update")
def update_status(fresh: bool = False) -> dict[str, Any]:
    """The installed and the newest version of the app on GitHub (the token is never sent)."""
    return {**updater.status(fresh), "restarts": callable(getattr(app.state, "restart", None))}


@app.post("/api/update/token")
def update_token(request: Request, token: str = Form(...)) -> dict[str, Any]:
    """Saves the GitHub token for updates in backend/.env (from the app's own page only)."""
    check_own_origin(request)
    try:
        updater.save_token(token, app.state.env_path or os.path.join(HERE, ".env"))
    except updater.UpdateError as e:
        raise HTTPException(422, str(e)) from e
    return update_status(fresh=True)


@app.post("/api/update")
def update_install(request: Request) -> dict[str, Any]:
    """Downloads the newest version over this folder, then restarts the app (when it was
    started from its icon), so the new code runs."""
    check_own_origin(request)
    if app.state.tuning["running"]:
        raise HTTPException(409, "eğitim sürüyor; güncelleme uygulamayı yeniden başlatır ve eğitimi yarıda keser. "
                                 "Eğitim bitince güncelle (sonuçlar saklanır).")
    if _ai_busy():  # the update stops the worker: the picture being made would be lost
        raise HTTPException(409, "bilgisayarında bir resim çiziliyor; güncelleme onu yarıda keserdi. "
                                 "Bitince ya da İptal edince güncelle.")
    try:
        done = updater.install()
    except updater.UpdateError as e:
        raise HTTPException(502, str(e)) from e
    local_client.stop()  # the next picture starts the new image code
    restart = getattr(app.state, "restart", None)
    if callable(restart):
        import threading

        threading.Timer(1.0, restart).start()  # after this answer has gone out
    return {**done, "restarting": callable(restart)}


LAYOUTS = {"side_by_side", "stack", "border", "ratio"}


@app.post("/api/effect")
async def effect(image: UploadFile = File(...), effect: str = Form(...), strength: int = Form(5),
                 other: UploadFile | None = File(None), other_first: bool = Form(False), labels: str = Form(""),
                 colour: str = Form("white"), ratio: str = Form("1:1")) -> dict[str, Any]:
    """`image` with a fixed look (effects.LOOKS) or put together with `other`, framed or
    shaped (LAYOUTS); see effects.py. On this computer's processor."""
    if effect not in effects.LOOKS and effect not in LAYOUTS:
        raise HTTPException(422, f"effect must be one of {sorted(effects.LOOKS) + sorted(LAYOUTS)}")
    if not 1 <= strength <= 10:
        raise HTTPException(422, "strength must be 1-10")
    _, _, img = await read_png(image, "image")
    img = img.convert("RGB")
    if effect in ("side_by_side", "stack"):
        if other is None:
            raise HTTPException(422, "other (the second picture) is required")
        _, _, second = await read_png(other, "other")
        try:
            names = json.loads(labels) if labels else []
        except ValueError:
            raise HTTPException(422, "labels must be a JSON list") from None
        if not isinstance(names, list):
            raise HTTPException(422, "labels must be a JSON list")
        names = [str(n)[:60] for n in names][:2]
        pair = (second.convert("RGB"), img) if other_first else (img, second.convert("RGB"))
        made = partial(effects.combine, *pair, stacked=effect == "stack", labels=names)
    elif effect == "border":
        if colour not in effects.COLOURS:
            raise HTTPException(422, "colour must be white or black")
        made = partial(effects.border, img, strength, colour)
    elif effect == "ratio":
        if ratio not in effects.RATIOS:
            raise HTTPException(422, f"ratio must be one of {sorted(effects.RATIOS)}")
        made = partial(effects.reshape, img, ratio)
    else:
        made = partial(effects.look, img, effect, strength)
    out = await run_in_threadpool(made)
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return {"image": base64.b64encode(buf.getvalue()).decode("ascii")}


# Training mode (tuning.py): one at a time, in the model process; its results kept here
# until the user picks one.
app.state.tuned_path = tuning.TUNED
app.state.tune_results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tune-results.json")


def _last_tuning(path: str) -> dict[str, Any]:
    """The last finished training's results, kept on disk so a restart or an update does not
    lose them before one is chosen; a fresh state when there are none (or they can't be read)."""
    fresh = {"running": False, "mode": None, "error": None, "baseline": None, "results": []}
    try:
        with open(path, encoding="utf-8") as f:
            kept = json.load(f)
        if kept.get("mode") in tuning.SPACES and isinstance(kept.get("results"), list):
            return {**fresh, "mode": kept["mode"], "baseline": kept.get("baseline"), "results": kept["results"]}
    except (OSError, ValueError, AttributeError):
        pass
    return fresh


app.state.tuning = _last_tuning(app.state.tune_results_path)


@app.post("/api/tune")
async def tune_start(request: Request, mode: str = Form(...), trials: int = Form(20),
                     images: list[UploadFile] = File(...), face: UploadFile | None = File(None),
                     more: list[UploadFile] = File(default_factory=list), targets: list[UploadFile] = File(default_factory=list),
                     expression: str = Form("happy"), level: str = Form(""), person: str = Form(""),
                     hair: str = Form("")) -> dict[str, Any]:
    """Starts training `mode` on the examples (images[i] with targets[i] when given; for swap
    the face photo, more of the same person and their hair as /api/swap takes it); GET
    /api/tune follows it."""
    check_own_origin(request)
    if not local_ai.hair_ok(hair):
        raise HTTPException(422, "hair must be style:colour from the app's choices")
    state = app.state.tuning
    if state["running"]:
        raise HTTPException(409, "bir eğitim zaten sürüyor")
    if mode not in tuning.SPACES:
        raise HTTPException(422, "mode must be swap or expression")
    if not 1 <= len(images) <= tuning.MAX_EXAMPLES:
        raise HTTPException(422, f"1-{tuning.MAX_EXAMPLES} örnek fotoğraf ver")
    if targets and len(targets) != len(images):
        raise HTTPException(422, "hedef sonuçlar örnek fotoğraflarla aynı sayıda olmalı (ya da hiç olmamalı)")
    if mode == "swap" and face is None:
        raise HTTPException(422, "yüz değiştirme eğitimi için yüz fotoğrafın gerekli")
    if mode == "expression" and expression not in local_ai.EXPRESSIONS:
        raise HTTPException(422, f"expression must be one of {sorted(local_ai.EXPRESSIONS)}")
    if not 1 <= trials <= tuning.MAX_TRIALS:
        raise HTTPException(422, f"trials must be 1-{tuning.MAX_TRIALS}")
    pictures = [(await read_png(f, "image"))[2].convert("RGB") for f in images]
    wanted = [(await read_png(f, "target"))[2].convert("RGB") for f in targets]
    own = (await read_png(face, "face"))[2].convert("RGB") if face is not None else None
    others = [(await read_png(f, "more"))[2].convert("RGB") for f in more[:4]]
    examples = [{"image": img, "face": own, "more": others, "target": wanted[i] if wanted else None,
                 "person": person or None, "expression": expression, "level": level, "hair": hair} for i, img in enumerate(pictures)]
    state.update(running=True, mode=mode, error=None, baseline=None, results=[])

    def work() -> None:
        try:
            found = app.state.local.tune(mode, examples, trials)
            state.update(baseline=found["baseline"], results=found["results"])
            try:
                with open(app.state.tune_results_path, "w", encoding="utf-8") as f:
                    json.dump({"mode": mode, "baseline": found["baseline"], "results": found["results"]}, f)
            except OSError as e:  # the results still show until the app closes
                print("tune results not kept:", e)
        except Exception as e:  # shown to the user; the trace goes to the console
            traceback.print_exception(type(e), e, e.__traceback__)
            state["error"] = f"eğitim yarıda kaldı: {e}"
        finally:
            state["running"] = False

    import threading

    threading.Thread(target=work, daemon=True).start()
    return {"started": True}


@app.get("/api/tune")
def tune_status() -> dict[str, Any]:
    state = app.state.tuning
    p = app.state.local.progress() if state["running"] else {}
    return {**state, "trial": p.get("trial", 0), "of": p.get("of", 0), "best": p.get("best", 0),
            "saved": {m: tuning.saved(m, app.state.tuned_path) for m in tuning.SPACES}}


class TuneChoice(BaseModel):
    mode: str
    index: int | None = None  # a result of the last training; None: back to the code's own


@app.post("/api/tune/choose")
def tune_choose(request: Request, body: TuneChoice) -> dict[str, Any]:
    """Keeps the chosen result's values as the feature's defaults, or (no index) removes them."""
    check_own_origin(request)
    if body.mode not in tuning.SPACES:
        raise HTTPException(422, "mode must be swap or expression")
    state = app.state.tuning
    if body.index is None:
        tuning.save(body.mode, None, app.state.tuned_path)
    else:
        if state["running"] or state["mode"] != body.mode or not 0 <= body.index < len(state["results"]):
            raise HTTPException(422, "böyle bir eğitim sonucu yok")
        tuning.save(body.mode, state["results"][body.index]["values"], app.state.tuned_path)
    return {"saved": tuning.saved(body.mode, app.state.tuned_path)}


class ToolRequest(BaseModel):
    name: str = Field(min_length=2, max_length=40)
    description: str = Field("", max_length=300)
    params: list[dict[str, Any]] = Field(default_factory=list, max_length=drawops.MAX_PARAMS)
    ops: list[Any] = Field(default_factory=list, max_length=drawops.MAX_OPS)
    kind: str = Field("ops", pattern="^(ops|python)$")
    code: str = Field("", max_length=cage.MAX_CODE)
    mode: str | None = Field(None, pattern="^(new|update)$")  # same name: update that one, or keep both


@app.get("/api/tools")
def tool_list() -> dict[str, Any]:
    return {"tools": drawops.all_tools(env_file())}


@app.post("/api/tools")
def tool_save(request: Request, body: ToolRequest) -> dict[str, Any]:
    """Saves a tool (from the app's own page only); checked op by op."""
    check_own_origin(request)
    try:
        return {"tool": drawops.save(env_file(), body.model_dump(exclude={"mode"}), body.mode)}
    except store.Exists as e:
        raise HTTPException(409, {"message": str(e), "id": e.rid, "name": e.name}) from e
    except drawops.ToolError as e:
        raise HTTPException(422, str(e)) from e
    except OSError as e:
        raise HTTPException(500, f"araç kaydedilemedi: {e}") from e


@app.delete("/api/tools/{rid}")
def tool_delete(request: Request, rid: str) -> dict[str, Any]:
    check_own_origin(request)
    if not drawops.delete(env_file(), rid):
        raise HTTPException(404, "böyle bir araç yok")
    return {"deleted": rid}


def pick_face(found: list[dict[str, Any]], who: str) -> dict[str, Any] | None:
    """The face `who` names (left, middle, right or 1-10 from the left), else the biggest."""
    if not found:
        return None
    by_x = sorted(found, key=lambda f: f["x"] + f["w"] / 2)
    if who == "left":
        return by_x[0]
    if who == "right":
        return by_x[-1]
    if who == "middle":
        return by_x[len(by_x) // 2]
    if who.isdigit() and 1 <= int(who) <= len(by_x):
        return by_x[int(who) - 1]
    return found[0]


@app.post("/api/tool")
async def tool_run(image: UploadFile = File(...), name: str = Form(...), args: str = Form(""),
                   who: str = Form(""), tool: str = Form("", max_length=200_000)) -> dict[str, Any]:
    """A saved tool, or `tool` (one the brain made for this request, not saved), run on
    `image` on this computer's processor (no model). `tool` is checked op by op like a saved one."""
    if tool.strip():
        try:
            given = drawops.checked(json.loads(tool))
        except ValueError:
            raise HTTPException(422, "tool must be JSON") from None
        except drawops.ToolError as e:
            raise HTTPException(422, str(e)) from e
        found: dict[str, Any] | None = given
    else:
        found = drawops.find(env_file(), name)
    if found is None:
        raise HTTPException(404, f"{name!r} adında kayıtlı bir araç yok")
    tool_def = found
    try:
        values = json.loads(args) if args.strip() else {}
    except ValueError:
        raise HTTPException(422, "args must be a JSON object") from None
    if not isinstance(values, dict):
        raise HTTPException(422, "args must be a JSON object")
    if drawops.unknown_args(tool_def, values):
        names = [p["name"] for p in tool_def.get("params") or []]
        raise HTTPException(422, f"{tool_def['name']!r} aracının {drawops.unknown_args(tool_def, values)} diye bir ayarı yok; "
                                 f"ayarları: {names or 'yok'}")
    _, _, img = await read_png(image, "image")
    img = img.convert("RGB")

    def made() -> Image.Image:
        face = None
        if drawops.uses_face(tool_def) and faces.available():
            face = pick_face(faces.find(img), who.strip().lower())
        return drawops.run(img, tool_def, values, face)

    try:
        out = await run_in_threadpool(made)
    except drawops.ToolError as e:
        raise HTTPException(422, str(e)) from e
    buf = io.BytesIO()
    out.save(buf, "PNG")
    return {"image": base64.b64encode(buf.getvalue()).decode("ascii")}


class RecipeRequest(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    steps: list[dict[str, Any]] = Field(max_length=recipes.MAX_STEPS)
    aliases: list[str] = Field(default_factory=list, max_length=5)
    mode: str | None = Field(None, pattern="^(new|update)$")  # same name: update that one, or keep both


def env_file() -> str:
    return app.state.env_path or os.path.join(HERE, ".env")


@app.get("/api/recipes")
def recipe_list() -> dict[str, Any]:
    return {"recipes": recipes.all_recipes(env_file())}


@app.post("/api/recipes")
def recipe_save(request: Request, body: RecipeRequest) -> dict[str, Any]:
    """Saves the user's recipe (from the app's own page only)."""
    check_own_origin(request)
    try:
        return {"recipe": recipes.save(env_file(), body.name, body.steps, body.aliases, body.mode)}
    except store.Exists as e:
        raise HTTPException(409, {"message": str(e), "id": e.rid, "name": e.name}) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except OSError as e:
        raise HTTPException(500, f"tarif kaydedilemedi: {e}") from e


@app.delete("/api/recipes/{rid}")
def recipe_delete(request: Request, rid: str) -> dict[str, Any]:
    check_own_origin(request)
    if not recipes.delete(env_file(), rid):
        raise HTTPException(404, "böyle bir tarifin yok (uygulamanın kendi tarifleri silinemez)")
    return {"deleted": rid}


class BrainRequest(BaseModel):
    message: str = Field(min_length=1, max_length=brain.MAX_MESSAGE)
    context: dict[str, Any] = Field(default_factory=dict)
    history: list[dict[str, Any]] = Field(default_factory=list, max_length=50)


# Tests replace this to avoid real calls to Google.
app.state.brain_post = brain.default_post
app.state.brain_get = brain.default_get


@app.post("/api/brain")
def brain_plan(request: Request, body: BrainRequest) -> dict[str, Any]:
    """The message planned as steps of the app's tools (from the app's own page only). When
    the brain can't answer: 503 with {"kind", "message"} (no key, the free limit, offline;
    for the limit also "scope" day|minute and "seconds" it waits), and the page goes on with
    its own word rules."""
    check_own_origin(request)
    # Measured here, never taken from the page.
    computer = {"ram_gb": local_ai.total_ram_gb(), "vram_gb": local_ai.describe_without_torch().get("card_gb"),
                "speed": local_ai.speed()}
    try:
        return brain.plan(body.message, {**body.context, "computer": computer}, body.history, app.state.env_path or os.path.join(HERE, ".env"),
                          app.state.brain_post)
    except brain.BrainError as e:
        detail: dict[str, Any] = {"kind": e.kind, "message": str(e)}
        if e.kind == "limit":
            detail.update(scope=e.scope, seconds=e.seconds)
        raise HTTPException(503, detail) from e


class ReferenceRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)


# One reference picture taken at a time (the page asks for one; a second is told to wait).
app.state.reference_lock = threading.Lock()
app.state.reference_fetch = meme_reference.fetch
app.state.reference_youtube = meme_reference.youtube


@app.post("/api/reference/fetch")
def reference_fetch(request: Request, body: ReferenceRequest) -> dict[str, Any]:
    """The reference picture the user asked for, small, as base64 PNG: from a direct picture
    link, or a YouTube video's own thumbnail (oEmbed). From the app's own page only; nothing
    is saved. 400 with a Turkish message when it can't be taken (see meme_reference)."""
    check_own_origin(request)
    if not app.state.reference_lock.acquire(blocking=False):
        raise HTTPException(429, "başka bir referans görseli alınıyor; bitince tekrar dene")
    try:
        take = app.state.reference_youtube if meme_reference.is_youtube(body.url) else app.state.reference_fetch
        png = take(body.url)
    except meme_reference.FetchError as e:
        raise HTTPException(400, str(e)) from None
    finally:
        app.state.reference_lock.release()
    return {"image": base64.b64encode(png).decode("ascii")}


# The brain's exam (exam.py): run in the background, followed by GET /api/exam.
app.state.exam_path = exam.REPORT
app.state.exam_pace = exam.PACE
app.state.exam = {"running": False, "done": 0, "of": 0, "error": None}


@app.post("/api/exam")
def exam_start(request: Request, ab: bool = False) -> dict[str, Any]:
    """Starts the brain's exam: every request in exam.json planned (nothing drawn, no tool
    saved) and graded; GET /api/exam follows it and gives the last report. ab: each request
    planned with both samplings (brain.SAMPLINGS a and b), about twice the requests."""
    check_own_origin(request)
    state = app.state.exam
    if state["running"]:
        raise HTTPException(409, "sınav zaten sürüyor")
    env_path = app.state.env_path or os.path.join(HERE, ".env")
    if not brain.settings(env_path)["enabled"]:
        raise HTTPException(422, "sınav için beyin açık olmalı (Gemini anahtarı kayıtlı ve Beyin açık)")
    state.update(running=True, done=0, of=len(exam.cases()), error=None)

    def progress(n: int, of: int) -> None:
        state.update(done=n, of=of)

    def work() -> None:
        try:
            report = exam.run(env_path, app.state.brain_post, progress, app.state.exam_pace,
                              samplings=tuple(brain.SAMPLINGS) if ab else (brain.SAMPLING,))
            exam.save(report, app.state.exam_path)
        except Exception as e:  # shown to the user; the trace goes to the console
            traceback.print_exception(type(e), e, e.__traceback__)
            state["error"] = f"sınav yarıda kaldı: {e}"
        finally:
            state["running"] = False

    import threading

    threading.Thread(target=work, daemon=True).start()
    return {"started": True, "of": state["of"]}


@app.get("/api/exam")
def exam_status() -> dict[str, Any]:
    report = exam.last(app.state.exam_path)
    return {**app.state.exam, "report": report, "text": exam.text(report) if report else ""}


@app.get("/api/brain")
def brain_settings() -> dict[str, Any]:
    return brain.settings(app.state.env_path or os.path.join(HERE, ".env"))


@app.post("/api/brain/settings")
def brain_save(request: Request, key: str | None = Form(None), model: str | None = Form(None),
               enabled: bool | None = Form(None)) -> dict[str, Any]:
    """Saves the Gemini key, the model and on/off in backend/.env (from the app's own page only)."""
    check_own_origin(request)
    path = app.state.env_path or os.path.join(HERE, ".env")
    try:
        brain.save(path, key, model, enabled)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    except OSError as e:
        raise HTTPException(500, f"ayar kaydedilemedi: {e}") from e
    shown = brain.settings(path)
    if key:  # a new key: tried at once, so a wrong one is said here and not at the first plan
        shown["test"] = brain.test(path, app.state.brain_get)
    return shown


@app.post("/api/cancel")
def cancel(request: Request, request_id: str = Form("")) -> dict[str, Any]:
    """Stops the picture (or training) being made on this computer: its worker is ended.
    request_id (from /api/progress): only that request, so a late press never stops the next."""
    check_own_origin(request)
    stop = getattr(app.state.local, "cancel", None)
    return {"cancelled": bool(stop and (stop(request_id) if request_id else stop()))}


class DiskModel(BaseModel):
    id: str = Field(min_length=3, max_length=200)


def _ai_busy() -> bool:
    """A picture or training is being made on this computer now."""
    busy = getattr(app.state.local, "progress", None)
    return bool(callable(busy) and busy().get("busy"))


def _not_busy() -> None:
    """Files are not taken away while a picture or training may be reading them."""
    if _ai_busy():
        raise HTTPException(409, "bir işlem sürüyor; bitince ya da iptal edince temizle")


@app.get("/api/disk")
def disk_report() -> dict[str, Any]:
    """What the app's downloads take on the disk, and what cleaning would free."""
    return disk.report()


@app.get("/api/models/status")
def models_status() -> dict[str, Any]:
    """Which models are on this computer, which are missing or half downloaded (see disk.py);
    names and sizes only."""
    return disk.models_status()


@app.post("/api/disk/clean")
def disk_clean(request: Request) -> dict[str, Any]:
    """Takes away download leftovers, old model revisions and full-size copies (see disk.py)."""
    check_own_origin(request)
    _not_busy()
    return disk.clean()


@app.post("/api/disk/delete-model")
def disk_delete_model(body: DiskModel, request: Request) -> dict[str, Any]:
    """Removes one downloaded model the app does not use."""
    check_own_origin(request)
    _not_busy()
    try:
        freed = disk.delete_model(body.id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"freed": freed, **disk.report()}


@app.get("/api/progress")
def progress() -> dict[str, Any]:
    """How far the picture being made on this computer is (for the page's progress bar)."""
    if not hasattr(app.state.local, "progress"):
        return {"busy": False, "stage": None, "step": 0, "steps": 0, "seconds": 0}
    return app.state.local.progress()


@app.post("/api/faces")
async def find_faces(image: UploadFile = File(...)) -> dict[str, Any]:
    """Faces in the picture (boxes in its pixels, biggest first), found on this computer."""
    _, _, img = await read_png(image, "image")
    if not faces.available():
        raise HTTPException(503, "yüz bulucu kurulu değil: uygulamayı kapatıp yeniden aç, eksik paket açılışta kurulur (olmazsa klasördeki Meme-Atolyesi-Windows dosyasına çift tıkla)")
    return {"faces": await run_in_threadpool(faces.find, img)}


@app.post("/api/look")
async def look(image: UploadFile = File(...)) -> dict[str, Any]:
    """What the picture is like, measured on this computer (photo_facts.read): its size, light
    and JPEG quality, and each face's place, size, turn and sharpness. The page sends these to
    the brain as text, so it can plan for the photo without the photo leaving this computer."""
    _, _, img = await read_png(image, "image")
    if not faces.available():
        raise HTTPException(503, "yüz bulucu kurulu değil: uygulamayı kapatıp yeniden aç, eksik paket açılışta kurulur (olmazsa klasördeki Meme-Atolyesi-Windows dosyasına çift tıkla)")
    return await run_in_threadpool(photo_facts.read, img)


@app.post("/api/person")
async def find_person(image: UploadFile = File(...), grow: float = Form(0.45), muscles: bool = Form(False),
                      area: str = Form("")) -> dict[str, Any]:
    """The faces and a mask of the people in the picture (red where a person is, transparent
    elsewhere; base64 PNG at the picture's size), widened by `grow` times the face's width.
    area "muscles" (or `muscles`, older pages): only the skin and the outline (see
    faces.muscle_mask), clothes keep their print. area "chest": the clothes over the chest
    (faces.chest_mask)."""
    _, _, img = await read_png(image, "image")
    if not 0 <= grow <= 1:
        raise HTTPException(422, "grow must be between 0 and 1")
    if not faces.available():
        raise HTTPException(503, "yüz bulucu kurulu değil: uygulamayı kapatıp yeniden aç, eksik paket açılışta kurulur (olmazsa klasördeki Meme-Atolyesi-Windows dosyasına çift tıkla)")

    def work() -> dict[str, Any]:
        found = faces.find(img)
        pixels = round(found[0]["w"] * grow) if found else round(max(img.size) * 0.07 * grow)
        if area == "chest" and found:
            mask = faces.chest_mask(img, found[0])
        elif (muscles or area == "muscles") and found:
            mask = faces.muscle_mask(img, pixels, keep=round(found[0]["w"] * 0.4), face=found[0])
        else:
            mask = faces.person_mask(img, pixels)
        red = Image.new("RGBA", img.size, (255, 59, 48, 255))
        red.putalpha(mask)
        buf = io.BytesIO()
        red.save(buf, format="PNG")
        out = {"faces": found, "person": base64.b64encode(buf.getvalue()).decode("ascii")}
        if (muscles or area == "muscles") and found:
            out["sleeves"] = faces.arms_covered(img, found[0])  # muscles under the sleeves, not bare arms
        return out

    return await run_in_threadpool(work)


def console_python() -> str:
    """python.exe next to pythonw.exe: the app runs windowless, the setup needs a console."""
    exe = sys.executable
    if os.path.basename(exe).lower() == "pythonw.exe":
        candidate = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.isfile(candidate):
            return candidate
    return exe


def check_own_origin(request: Request) -> None:
    """Only the app's own pages may start the setup, not another website open in the browser."""
    origin = request.headers.get("origin")
    if origin is None:
        return  # not a browser page (browsers always send Origin with a POST from a page)
    if origin in ORIGINS or urlparse(origin).netloc == request.headers.get("host", ""):
        return
    raise HTTPException(403, "setup can only be started from the app's own page")


class _Opened:
    """A setup opened through Windows like a double-click: no process to watch."""

    def poll(self) -> None:
        return None


def setup_status() -> dict[str, Any]:
    proc = app.state.setup
    if proc is None:
        return {"running": False, "returncode": None}
    code = proc.poll()
    return {"running": code is None, "returncode": code}


def note(line: str) -> None:
    try:
        with open(os.path.join(HERE, "launch.log"), "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")
    except OSError:
        pass


def open_setup() -> Any:
    """Starts the setup in a window the user can watch."""
    if os.name == "nt":
        # The app runs without a console (pythonw), and a child started from it with
        # CREATE_NEW_CONSOLE can fail on its missing handles. Opening the .bat as a
        # double-click would is the reliable way.
        bat = os.path.join(ROOT, "Yerel-Yapay-Zeka-Kur-Windows.bat")
        if os.path.isfile(bat) and app.state.startfile is not None:
            app.state.startfile(bat)
            return _Opened()
        cmd = [console_python(), os.path.join(HERE, "setup_local_ai.py"), "--pause"]
        return app.state.popen(
            cmd, cwd=HERE, creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
            stdin=subprocess.DEVNULL if sys.stdin is None else None,
        )
    cmd = [console_python(), os.path.join(HERE, "setup_local_ai.py"), "--pause"]
    log = open(os.path.join(HERE, "setup-local.log"), "ab")
    return app.state.popen(cmd, cwd=HERE, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


@app.post("/api/local-setup")
def start_local_setup(request: Request) -> dict[str, Any]:
    check_own_origin(request)
    if setup_status()["running"]:
        return setup_status()
    try:
        app.state.setup = open_setup()
    except Exception as e:
        note("local setup could not start\n" + traceback.format_exc())
        raise HTTPException(500, f"setup could not start: {type(e).__name__}: {e}") from e
    note("local setup started")
    return setup_status()


@app.get("/api/local-setup")
def local_setup_status() -> dict[str, Any]:
    return setup_status()


# --- The pages -------------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGES = {"index.html", "meme.html", "service-worker.js"}
FOLDERS = {"/dist": "dist", "/images": "images", "/src/meme-app": "src/meme-app", "/src/js/libs": "src/js/libs"}


CAGE_PAGE = os.path.join(ROOT, "src", "meme-app", "cage")


@app.get("/cage/{name}", include_in_schema=False)
def cage_page(request: Request, name: str) -> FileResponse:
    """The cage's page and script, with its policy (cage.csp)."""
    if name not in ("cage.html", "cage.js"):
        raise HTTPException(404, "not found")
    return FileResponse(os.path.join(CAGE_PAGE, name), headers={
        "Content-Security-Policy": cage.csp(request.headers.get("host", "localhost:8787")),
        "Access-Control-Allow-Origin": "*", "X-Content-Type-Options": "nosniff"})


@app.get("/cage/pyodide/{name}", include_in_schema=False)
def cage_file(name: str) -> FileResponse:
    """The downloaded Pyodide files, readable by the origin-less cage (the * is for it; they
    are the same public files as on the npm registry)."""
    if name not in cage.files() or not os.path.isfile(os.path.join(cage.DIR, name)):
        raise HTTPException(404, "not found")
    kind = "application/wasm" if name.endswith(".wasm") else "text/javascript" if name.endswith((".js", ".mjs")) else None
    return FileResponse(os.path.join(cage.DIR, name), media_type=kind,
                        headers={"Access-Control-Allow-Origin": "*", "Cache-Control": "max-age=86400"})


@app.get("/api/cage")
def cage_status() -> dict[str, Any]:
    return cage.status()


@app.post("/api/cage/setup")
def cage_setup(request: Request) -> dict[str, Any]:
    """Downloads the Python cage's files once (about 10 MB, each checked against its hash)."""
    check_own_origin(request)
    return cage.start()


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
