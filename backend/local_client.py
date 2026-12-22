"""Runs the local image models in a separate process (local_worker.py) for the app.

The same interface as local_ai (available, describe, generate, edit), so app.py can use
either. When the worker dies, from a crash in the graphics driver or running out of
memory, the request fails with its exit code and the end of its log, the app stays up,
and the next request starts a new worker.
"""

from __future__ import annotations

import base64
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Any

import logs

from PIL import Image

import local_ai

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "local-ai-worker.log")
# The worker program; tests replace it.
WORKER = [os.path.join(HERE, "local_worker.py")]

_lock = threading.Lock()
_proc: subprocess.Popen | None = None
_log_file: Any = None
# A request whose worker says nothing (no progress, no answer) for this long is stopped: the
# worker is ended and the next request starts a new one. Loading a model from a slow disk or
# downloading one says nothing for minutes, so this is generous (LOCAL_STALL_MINUTES in .env).
STALL_SECONDS = 15 * 60
_ended: dict[str, str] = {}  # why the running request's worker was ended: "cancel" or "stall"
_heard = [0.0]  # when the running request's worker last said something
_requests = 0  # requests made so far, for each one's id



class Cancelled(RuntimeError):
    """The user stopped the request (cancel)."""


def stall_seconds() -> float:
    try:
        return max(60.0, float(os.environ.get("LOCAL_STALL_MINUTES", "")) * 60)
    except ValueError:
        return STALL_SECONDS


def _kill(proc: subprocess.Popen) -> None:
    """Ends the worker with anything it started (on Windows the venv's python.exe starts the
    real one), without a console window."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        elif os.getpgid(proc.pid) == proc.pid:  # its own group (_start), never the app's
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        proc.kill()  # when the above could not
    except OSError:
        pass


def _drop(proc: subprocess.Popen) -> int:
    """Ends the worker, closes the app's ends of its pipes and forgets it; its exit code."""
    global _proc
    _kill(proc)
    code = proc.wait(timeout=30)
    for stream in (proc.stdin, proc.stdout):
        try:
            if stream is not None:
                stream.close()
        except OSError:
            pass
    if _proc is proc:
        _proc = None
    return code


def cancel(request_id: str | None = None) -> bool:
    """Stops the running request by ending its worker (the next request starts a new one);
    False when nothing was running, or when it is not the one named by request_id."""
    proc = _proc
    if not _status["busy"] or proc is None or proc.poll() is not None:
        return False
    if request_id and request_id != _status.get("request_id"):
        return False
    _ended["why"] = "cancel"
    local_ai._note("request cancelled by the user: ending the worker")
    _kill(proc)
    return True


def _watch(proc: subprocess.Popen) -> None:
    """Ends proc when the request it runs has been silent for stall_seconds()."""
    limit = stall_seconds()
    while _status["busy"] and _proc is proc and proc.poll() is None:
        if time.time() - _heard[0] > limit:
            _ended["why"] = "stall"
            local_ai._note(f"worker silent for {limit / 60:.0f} minutes: ending it")
            _kill(proc)
            return
        time.sleep(min(5.0, limit / 10))

# Windows exit codes worth naming.
KNOWN_EXITS = {
    0xC0000005: "erişim hatası (genellikle ekran kartı sürücüsü)",
    0xC0000409: "ani kapanma (genellikle ekran kartı sürücüsü ya da PyTorch)",
    0xC0000017: "bellek yetmedi",
    0xC000012D: "bellek yetmedi (sanal bellek)",
}


def available() -> bool:
    return local_ai.available()


def describe() -> dict[str, Any]:
    info = local_ai.describe_without_torch()
    info["worker"] = "running" if _proc is not None and _proc.poll() is None else "stopped"
    return info


def prepare() -> None:
    """Nothing to do ahead: the worker starts with the first request."""


def python() -> str:
    """python.exe next to pythonw.exe: the worker needs real standard streams."""
    exe = sys.executable
    if os.path.basename(exe).lower() == "pythonw.exe":
        candidate = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.isfile(candidate):
            return candidate
    return exe


def worker_env(windows: bool) -> dict:
    """The worker's environment. Elsewhere expandable segments reduce CUDA allocator
    fragmentation; on Windows PyTorch's expandable segments fail inside the allocator
    ("!handles_.at(i) INTERNAL ASSERT FAILED ... CUDACachingAllocator.cpp:487", PyTorch 2.14
    with CUDA 13), so there they are taken out even of a PYTORCH_CUDA_ALLOC_CONF set in .env
    or Windows; the person's other allocator settings stay."""
    env = os.environ.copy()
    if not windows:
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        return env
    conf = env.get("PYTORCH_CUDA_ALLOC_CONF")
    if conf is not None:
        parts = [p.strip() for p in conf.split(",") if p.strip()]
        kept = [p for p in parts if p.split(":")[0].strip().lower() != "expandable_segments"]
        if len(kept) != len(parts):
            local_ai._note(f"PYTORCH_CUDA_ALLOC_CONF={conf}: expandable_segments left out on Windows "
                           "(it fails inside PyTorch's CUDA allocator there)")
        if kept:
            env["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(kept)
        else:
            del env["PYTORCH_CUDA_ALLOC_CONF"]
    return env


def _start() -> subprocess.Popen:
    global _log_file
    if _log_file is None or _log_file.closed:
        logs.rotate(LOG)
        _log_file = open(LOG, "ab")
    _log_file.write(time.strftime("\n%Y-%m-%d %H:%M:%S worker start\n").encode())
    _log_file.flush()
    # Windows: no console window, and a lower priority, so the computer stays usable while a
    # picture is drawn (local_ai.gentle does the same elsewhere).
    flags = (getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)) if os.name == "nt" else 0
    env = worker_env(os.name == "nt")
    return subprocess.Popen(
        [python(), *WORKER],
        cwd=HERE,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=_log_file,
        creationflags=flags,
        env=env,
        start_new_session=os.name != "nt",  # its own group, ended whole (_kill)
    )


def _tail(lines: int = 6) -> str:
    try:
        with open(LOG, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 4000))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    useful = [l for l in text.splitlines() if l.strip() and "it/s]" not in l and "Warning" not in l]
    return " | ".join(useful[-lines:])


def exit_reason(code: int) -> str:
    unsigned = code & 0xFFFFFFFF
    name = KNOWN_EXITS.get(unsigned)
    return f"çıkış kodu {code} (0x{unsigned:08X}{', ' + name if name else ''})"


_status: dict[str, Any] = {"busy": False, "stage": None, "phase": None, "step": 0, "steps": 0, "since": 0.0, "request_id": None}


def _report(line: bytes) -> bool:
    """Takes in a progress line from the worker; False for anything else (the answer)."""
    try:
        message = json.loads(line)
    except ValueError:
        return False
    if "trial" in message:  # training: one try of the settings done
        _status.update(stage="trial", trial=int(message["trial"]), of=int(message.get("of") or 0),
                       best=float(message.get("best") or 0))
        return True
    if "progress" in message:
        _status.update(stage="steps", step=int(message["progress"]), steps=int(message.get("steps") or 0))
        return True
    if "stage" in message:
        stage = str(message["stage"])
        if stage == "refine":  # the steps that follow are the last touch
            _status.update(phase="refine")
        else:
            _status.update(stage=stage, step=0, steps=0)
        return True
    return False


def progress() -> dict[str, Any]:
    """What the running request is doing: stage (start, load, steps), step of steps, seconds."""
    s = dict(_status)
    s["seconds"] = round(time.time() - s.pop("since"), 1) if s["busy"] else 0
    return s


def _ask(request: dict[str, Any]) -> tuple[bytes, str]:
    answer = _answer(request)
    return base64.b64decode(answer["image"]), str(answer.get("prompt") or request.get("prompt", ""))


def _answer(request: dict[str, Any]) -> dict[str, Any]:
    """The worker's answer to request (an error raised when it failed)."""
    global _proc, _requests
    with _lock:
        if _proc is None or _proc.poll() is not None:
            if _proc is not None:
                _drop(_proc)
            _proc = _start()
        proc = _proc
        try:
            assert proc.stdin is not None and proc.stdout is not None
            _ended.clear()
            _requests += 1
            _heard[0] = time.time()
            _status.update(busy=True, stage="start", phase=None, step=0, steps=0, trial=0, of=0, best=0.0,
                           since=time.time(), request_id=f"{os.getpid()}-{_requests}")
            threading.Thread(target=_watch, args=(proc,), daemon=True).start()
            proc.stdin.write((json.dumps(request) + "\n").encode())
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                _heard[0] = time.time()
                if not line or not _report(line):
                    break
        except (BrokenPipeError, OSError):
            line = b""
        finally:
            _status.update(busy=False, stage=None)
        if not line:
            try:
                proc.wait(timeout=30)  # its own exit code, when it is ending by itself
            except subprocess.TimeoutExpired:
                pass
            code = _drop(proc)
            why = _ended.pop("why", None)
            if why == "cancel":
                local_ai._note("request ended: cancelled by the user (not a model error)")
                raise Cancelled("işlem iptal edildi")
            if why == "stall":
                local_ai._note(f"request ended: no progress for {stall_seconds() / 60:.0f} minutes, the worker was stopped")
                raise RuntimeError(f"yapay zekâ işlemi {stall_seconds() / 60:.0f} dakikadır hiç ilerlemiyordu, durduruldu; "
                                   f"bir daha dene. Son kayıt: {_tail() or '-'}")
            local_ai._note(f"worker died, {exit_reason(code)}")
            raise RuntimeError(f"yapay zekâ işlemi çöktü, {exit_reason(code)}. Son kayıt: {_tail() or '-'}")
        try:
            answer = json.loads(line)
            if not isinstance(answer, dict):
                raise ValueError("not an object")
        except ValueError as e:
            _drop(proc)  # what it says next would be taken for the next request's answer
            local_ai._note("the worker's answer could not be read: ending it")
            raise RuntimeError("yapay zekâ işleminin cevabı okunamadı; bir daha dene (unreadable worker answer)") from e
    if not answer.get("ok"):
        raise RuntimeError(answer.get("error") or "unknown error")
    return answer


def _b64png(img: Image.Image | None) -> str | None:
    if img is None:
        return None
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate(prompt: str, api_size: str) -> tuple[bytes, str]:
    """The PNG and the (English) prompt the model was given."""
    return _ask({"op": "generate", "prompt": prompt, "size": api_size})


def stop() -> None:
    """Ends the worker (after an update, so the next request starts the new code)."""
    with _lock:
        if _proc is not None:
            _drop(_proc)


def sharpen(image: Image.Image) -> tuple[bytes, str]:
    """The picture redrawn sharper by the super-resolution network (bigger when small)."""
    return _ask({"op": "sharpen", "image": _b64png(image)})


def hair_fix(image: Image.Image) -> tuple[bytes, str, list[str]]:
    """The rough bits round the hair taken away (hairfix.fix), and what was done, in words."""
    answer = _answer({"op": "hair_fix", "image": _b64png(image)})
    return base64.b64decode(answer["image"]), "", [str(a) for a in answer.get("advice") or []]


def meaning(text: str) -> dict | None:
    """The request matched by meaning (meaning.match), or None."""
    return _answer({"op": "meaning", "text": text}).get("match")


def erase(image: Image.Image, mask: Image.Image | None, where: str = "all") -> tuple[bytes, str]:
    """image with the mask's painted part, or with no mask its caption (in `where`), erased
    and filled in (see erase.py)."""
    return _ask({"op": "erase", "image": _b64png(image), "mask": _b64png(mask) if mask is not None else None, "where": where})


def express(image: Image.Image, expression: str, person: str | None = None, level: str = "") -> tuple[bytes, str]:
    """image with a face given another expression (see local_ai.express)."""
    return _ask({"op": "expression", "image": _b64png(image), "expression": expression, "person": person, "level": level})


def swap(image: Image.Image, face: Image.Image | None, everyone: bool = False, mode: str = "swap",
         person: str | None = None, source_person: str | None = None, both: bool = False,
         adjust: dict[str, float] | None = None, preview: bool = False,
         more: list[Image.Image] | None = None, hair: str = "",
         hair_photo: Image.Image | None = None,
         edit_prompt: str = "", keep_hair: bool = False) -> tuple[bytes, str, list[str], dict[str, Any]]:
    """image with the face of the person in `face`, or of another person in image (see
    local_ai.swap), the prompt the model drew the head with when edit_prompt (what the user
    wants it to look like, in their words) was given ("" otherwise), and what would make it
    better (local_ai.advice), and how alike the new face is (local_ai.checks)."""
    request = {"op": "swap", "image": _b64png(image), "face": _b64png(face), "everyone": everyone, "mode": mode,
               "person": person, "source_person": source_person, "both": both, "adjust": adjust,
               "preview": preview, "more": [_b64png(m) for m in more or []], "hair": hair,
               "hair_photo": _b64png(hair_photo) if hair_photo is not None else None, "edit_prompt": edit_prompt,
               "keep_hair": keep_hair}
    answer = _answer(request)
    used = str(answer.get("prompt") or "") if edit_prompt else ""
    checks = answer.get("checks") if isinstance(answer.get("checks"), dict) else {}
    return base64.b64decode(answer["image"]), used, [str(a) for a in answer.get("advice") or []], checks


def tune(mode: str, examples: list[dict[str, Any]], trials: int) -> dict[str, Any]:
    """Training (tuning.run in the worker): examples [{"image", "face"?, "target"?, "more"?,
    "person"?, "expression"?, "level"?}] of PIL images; {"baseline", "results"}, each
    result's images as base64 PNG."""
    request = {"op": "tune", "mode": mode, "trials": trials, "examples": [
        {k: (_b64png(v) if isinstance(v, Image.Image) else [_b64png(m) for m in v] if k == "more" else v)
         for k, v in ex.items() if v is not None} for ex in examples]}
    answer = _answer(request)
    return {"baseline": answer.get("baseline"), "results": answer.get("results") or []}


def edit(prompt: str, image: Image.Image, mask: Image.Image | None, strength: float | None = None,
         lines: bool | str = False, keep_print: bool = False) -> tuple[bytes, str]:
    return _ask({"op": "edit", "prompt": prompt, "image": _b64png(image), "mask": _b64png(mask), "strength": strength,
                 "lines": lines, "keep_print": keep_print})
