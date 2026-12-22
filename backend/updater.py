"""Updates the app from its GitHub repository: the "Güncelle" button.

The newest commit of UPDATE_BRANCH in UPDATE_REPO is downloaded as a zip (GitHub's own
archive of the repository) and its files are written over the app's folder. Files that
belong to this computer are never touched: backend/.env (keys and settings), the Python
environments, the browser profile, logs and the local AI state. Files the update removed are
left where they are (they do no harm).

The repository is private, so the download needs a GitHub token with read access to it
(UPDATE_TOKEN in backend/.env). The token stays in this process: it is sent to GitHub only,
never to the page.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import zipfile
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STATE = os.path.join(HERE, ".update.json")
VERSION = os.path.join(HERE, "VERSION")
REPO = "electraboy11-alt/minipaint-ai"
BRANCH = "claude/python-backend"
MAX_BYTES = 300 * 1024 * 1024
TOKEN_FORMAT = re.compile(r"^(github_pat_|ghp_)[A-Za-z0-9_]{20,255}$")
# Never written by an update: they belong to this computer.
KEEP_DIRS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".app-profile", ".app-webview"}
KEEP_FILES = {"backend/.env", "backend/.local-ai.json", "backend/.update.json", "backend/brain-usage.json", "backend/brain-metrics.jsonl", "backend/brain-metrics.old.jsonl", "backend/recipes.json", "backend/tools.json", "backend/tuned.json", "backend/tune-results.json", "backend/exam-report.json"}


class UpdateError(RuntimeError):
    pass


def repo() -> str:
    return os.environ.get("UPDATE_REPO", "").strip() or REPO


def branch() -> str:
    return os.environ.get("UPDATE_BRANCH", "").strip() or BRANCH


def token() -> str:
    return os.environ.get("UPDATE_TOKEN", "").strip()


def _get(url: str, accept: str = "application/vnd.github+json", limit: int = 4 * 1024 * 1024, use_token: bool = True) -> bytes:
    headers = {"Accept": accept, "User-Agent": "meme-atolyesi-updater", "X-GitHub-Api-Version": "2022-11-28"}
    if use_token and token():
        headers["Authorization"] = f"Bearer {token()}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
            data = r.read(limit + 1)
    except urllib.error.HTTPError as e:
        limited = e.headers.get("X-RateLimit-Remaining") == "0"
        if "Authorization" in headers and e.code in (401, 403, 404) and not limited:
            # A key that doesn't work (expired, or for other repositories): a public
            # repository is read without one.
            try:
                return _get(url, accept, limit, use_token=False)
            except UpdateError:
                pass
        raise UpdateError(_refusal(e.code, limited)) from e
    except (urllib.error.URLError, OSError) as e:
        raise UpdateError(f"GitHub'a ulaşılamadı; internet bağlantını kontrol et ({e})") from e
    if len(data) > limit:
        raise UpdateError("indirilen dosya beklenenden büyük")
    return data


def _refusal(code: int, rate_limited: bool) -> str:
    """What to do about GitHub refusing a request, in words the user can act on. Every
    answer that needs a (new or changed) key says "anahtar", so the page offers the key box."""
    if rate_limited:
        return "GitHub kısa süreliğine sınır koydu; birkaç dakika sonra yeniden dene (HTTP 403)"
    if not token():
        return "güncellemeleri indirmek için GitHub anahtarı gerekiyor (HTTP %d)" % code
    if code == 401:
        return "anahtar geçersiz ya da süresi dolmuş: yeni bir anahtar oluşturup gir (HTTP 401)"
    if code == 404:
        return (
            "anahtar çalışıyor ama minipaint-ai deposunu göremiyor: GitHub'da anahtarın ayarlarını aç "
            "(Settings → Developer settings → Fine-grained tokens → anahtarın adı → Edit), "
            "Repository access → Only select repositories → minipaint-ai seç, Save; "
            "sonra burada yeniden dene. Yeni anahtar girmen gerekmez (HTTP 404)"
        )
    return (
        "anahtarın bu depoyu okuma izni yok: anahtarın ayarlarında Repository permissions → Contents → "
        "Read-only seç, Save; sonra burada yeniden dene (HTTP %d)" % code
    )


def _log(line: str) -> None:
    try:
        with open(os.path.join(HERE, "launch.log"), "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + "update: " + line + "\n")
    except OSError:
        pass


def current() -> str | None:
    """The commit this folder came from: the last update's, else the one the zip was made
    from (backend/VERSION, filled in by git when the archive is made)."""
    try:
        with open(STATE, encoding="utf-8") as f:
            sha = json.load(f).get("sha")
        if sha:
            return str(sha)
    except (OSError, ValueError):
        pass
    try:
        with open(VERSION, encoding="utf-8") as f:
            sha = f.read().strip()
    except OSError:
        return None
    return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else None


def latest() -> dict[str, str]:
    data = json.loads(_get(f"https://api.github.com/repos/{repo()}/commits/{urllib.request.quote(branch(), safe='')}"))
    commit = data.get("commit") or {}
    return {
        "sha": str(data.get("sha", "")),
        "message": str(commit.get("message", "")).split("\n")[0][:200],
        "date": str((commit.get("committer") or {}).get("date", "")),
    }


_cache: tuple[float, dict[str, Any]] | None = None


def status(fresh: bool = False) -> dict[str, Any]:
    """What the page shows: the installed and the newest version, and whether a token is
    needed. Asked of GitHub at most every 10 minutes unless `fresh`."""
    global _cache
    if not fresh and _cache and time.time() - _cache[0] < 600:
        return _cache[1]
    have = current()
    answer: dict[str, Any] = {"current": have, "has_token": bool(token()), "available": False, "latest": None, "error": None}
    try:
        newest = latest()
        answer["latest"] = newest
        answer["available"] = newest["sha"] != have
    except UpdateError as e:
        answer["error"] = str(e)
        _log(f"{repo()} {branch()}: {e}")
    answer["needs_token"] = answer["error"] is not None and not token()
    # A key that works but can't see the repository is changed on GitHub, not replaced here.
    answer["fix_on_github"] = bool(answer["error"]) and "Yeni anahtar girmen gerekmez" in answer["error"]
    _cache = (time.time(), answer)
    return answer


def _kept(rel: str) -> bool:
    parts = rel.split("/")
    return rel in KEEP_FILES or any(p in KEEP_DIRS for p in parts) or rel.endswith(".log")


def install_zip(data: bytes, root: str = ROOT) -> int:
    """Writes the files of a GitHub archive (one top folder) over `root`; returns how many."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise UpdateError("indirilen güncelleme bozuk") from e
    names = [i for i in archive.infolist() if not i.is_dir()]
    tops = {i.filename.split("/", 1)[0] for i in names}
    if len(tops) != 1 or not any(i.filename.endswith("/backend/app.py") for i in names):
        raise UpdateError("indirilen dosya bu uygulamaya ait görünmüyor")
    root = os.path.realpath(root)
    plan = []
    for info in names:
        rel = info.filename.split("/", 1)[1] if "/" in info.filename else ""
        if not rel or _kept(rel):
            continue
        target = os.path.realpath(os.path.join(root, *rel.split("/")))
        if os.path.isabs(rel) or ".." in rel.split("/") or not target.startswith(root + os.sep):
            raise UpdateError(f"güncellemede geçersiz dosya yolu: {rel}")
        plan.append((info, target))
    written = 0
    for info, target in plan:  # every path checked before anything is written
        os.makedirs(os.path.dirname(target), exist_ok=True)
        tmp = target + ".update-tmp"
        with archive.open(info) as src, open(tmp, "wb") as out:
            out.write(src.read())
        os.replace(tmp, target)
        written += 1
    return written


def install() -> dict[str, Any]:
    """Downloads the newest version and writes it over this folder."""
    global _cache
    newest = latest()
    data = _get(f"https://api.github.com/repos/{repo()}/zipball/{newest['sha']}", accept="application/vnd.github+json", limit=MAX_BYTES)
    count = install_zip(data)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump({"sha": newest["sha"], "installed": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    _cache = None
    return {"installed": count, "sha": newest["sha"], "message": newest["message"]}


def save_token(value: str, env_path: str) -> None:
    """Puts UPDATE_TOKEN in backend/.env (replacing an old one) and in this process."""
    value = value.strip()
    if not TOKEN_FORMAT.match(value):
        raise UpdateError("bu bir GitHub anahtarına benzemiyor (github_pat_ ya da ghp_ ile başlamalı)")
    lines: list[str] = []
    try:
        with open(env_path, "rb") as f:
            raw = f.read()
    except OSError:
        raw = b""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # saved by an editor in the Windows Turkish code page
        text = raw.decode("cp1254", errors="replace")
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("UPDATE_TOKEN=")]
    lines.append(f"UPDATE_TOKEN={value}")
    with open(env_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.environ["UPDATE_TOKEN"] = value
    global _cache
    _cache = None
