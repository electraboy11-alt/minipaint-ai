"""The Python cage: Python code the brain writes (a "code tool") runs in the browser, inside
Pyodide (Python compiled to WebAssembly), never on this computer itself.

The walls, from the outside in (src/meme-app/cage/cage.js does the browser half):

1. A sandboxed iframe (sandbox="allow-scripts", nothing else): its page has no origin of its
   own ("null"), so it cannot read the app's storage, its page or its cookies, and cannot
   open windows, navigate the app or send forms.
2. Its page comes with a Content-Security-Policy (CSP below) that lets it fetch only the
   Pyodide files under /cage/pyodide/: not the app's /api, not the internet.
3. The Python runs in a Web Worker started by that page; the worker inherits the policy and
   is stopped (terminated) after TIME_LIMIT seconds. Python's files are a memory-only
   file system inside the worker; it has no way to the real disk.
4. The backend refuses every request from an origin-less ("null") page except the Pyodide
   files (app.py, no_cage_requests), and its own-origin checks refuse them too.

Nothing here runs the brain's code: the backend only parses it (ast.parse, which reads and
never runs) to tell the model about a typing mistake at once.

The Pyodide files are downloaded once (about 10 MB) from the npm registry (the core) and
jsDelivr (numpy and Pillow), each checked against a pinned SHA-512 or the SHA-256 in the
checked core's pyodide-lock.json, into backend/models/pyodide/. Pyodide: MPL-2.0; numpy:
BSD-3-Clause; Pillow: MIT-CMU.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import os
import tarfile
import threading
import urllib.request
from typing import Any

VERSION = "314.0.8"
CORE_URL = f"https://registry.npmjs.org/pyodide/-/pyodide-{VERSION}.tgz"
CORE_SHA512 = "74Wq1kXOC+CCEzAfxuRAO701nAcCMLjf8NrwvWpu8S41dVMXwXmLQ05dYB+F4e46AdnGo0oq7YHSVUpHsoarLQ=="
PACKAGES_URL = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"
PACKAGES = ("numpy", "pillow")
CORE_FILES = ("pyodide.js", "pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")
HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "models", "pyodide")
MAX_DOWNLOAD = 40 * 1024 * 1024
MAX_CODE = 8000
TIME_LIMIT = 20

_state: dict[str, Any] = {"running": False, "error": None, "done": 0, "total": 0}
_lock = threading.Lock()


def csp(host: str) -> str:
    """The policy of the cage's page (and so of its worker): scripts and fetches only from
    /cage/ on this app's own address; no images, styles, frames, forms or other hosts."""
    here = f"http://{host}"
    return ("default-src 'none'; "
            f"script-src {here}/cage/ 'wasm-unsafe-eval'; "
            "worker-src blob:; "
            f"connect-src {here}/cage/pyodide/; "
            "base-uri 'none'; form-action 'none'; frame-ancestors *")


def files() -> set[str]:
    """The files /cage/pyodide/ serves: the core and the two packages' wheels."""
    names = set(CORE_FILES)
    try:
        with open(os.path.join(DIR, "pyodide-lock.json"), encoding="utf-8") as f:
            lock = json.load(f)
        names |= {lock["packages"][p]["file_name"] for p in PACKAGES}
    except (OSError, ValueError, KeyError):
        pass
    return names


def ready() -> bool:
    return all(os.path.isfile(os.path.join(DIR, n)) for n in files()) and len(files()) == len(CORE_FILES) + len(PACKAGES)


def status() -> dict[str, Any]:
    return {"ready": ready(), "version": VERSION, "running": _state["running"], "error": _state["error"],
            "done": _state["done"], "total": _state["total"]}


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "meme-atolyesi"})
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length") or 0)
        _state["total"] += total
        chunks, size = [], 0
        while True:
            chunk = r.read(256 * 1024)
            if not chunk:
                break
            size += len(chunk)
            _state["done"] += len(chunk)
            if size > MAX_DOWNLOAD:
                raise ValueError("indirilen dosya beklenenden büyük")
            chunks.append(chunk)
    return b"".join(chunks)


def _write(name: str, data: bytes) -> None:
    part = os.path.join(DIR, name + ".part")
    with open(part, "wb") as f:
        f.write(data)
    os.replace(part, os.path.join(DIR, name))


def install(get: Any = None) -> None:
    """Downloads and checks the files (each against its pinned hash), then puts them in DIR.
    Raises ValueError (a wrong hash) or OSError (offline, a full disk)."""
    get = get or _get
    os.makedirs(DIR, exist_ok=True)
    core = get(CORE_URL)
    if base64.b64encode(hashlib.sha512(core).digest()).decode() != CORE_SHA512:
        raise ValueError("Pyodide indirildi ama doğrulanamadı (bozuk ya da değiştirilmiş); tekrar dene")
    taken: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(core), mode="r:gz") as tar:
        for name in CORE_FILES:
            member = tar.getmember("package/" + name)
            if not member.isfile():
                raise ValueError(f"{name} Pyodide paketinde bir dosya değil")
            taken[name] = tar.extractfile(member).read()  # type: ignore[union-attr]
    lock = json.loads(taken["pyodide-lock.json"])
    for p in PACKAGES:
        entry = lock["packages"][p]
        name = os.path.basename(entry["file_name"])
        data = get(PACKAGES_URL + name)
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError(f"{p} indirildi ama doğrulanamadı (bozuk ya da değiştirilmiş); tekrar dene")
        taken[name] = data
    for name, data in taken.items():
        if name != "pyodide-lock.json":
            _write(name, data)
    _write("pyodide-lock.json", taken["pyodide-lock.json"])  # last: ready() needs it


def start() -> dict[str, Any]:
    """Starts install() in the background (once); status() follows it."""
    with _lock:
        if not _state["running"] and not ready():
            _state.update(running=True, error=None, done=0, total=0)
            threading.Thread(target=_run, daemon=True).start()
    return status()


def _run() -> None:
    try:
        install()
    except (OSError, ValueError, KeyError, tarfile.TarError) as e:
        _state["error"] = f"Python kafesi kurulamadı: {e}"
    finally:
        _state["running"] = False


def check_code(code: str) -> str:
    """"" when `code` reads as Python and has run(img, args, face); else what is wrong, for
    the model. Only parsed, never run."""
    if not code.strip():
        return "code is empty"
    if len(code) > MAX_CODE:
        return f"code is longer than {MAX_CODE} characters; make it shorter"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError at line {e.lineno}: {e.msg}"
    runs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"]
    if not runs:
        return "define def run(img, args, face): at the top level; it returns the new picture"
    if len(runs[0].args.args) != 3:
        return "run takes exactly three arguments: run(img, args, face)"
    return ""
