"""Disk cleaning: what the app's downloads leave on the computer, and taking it away.

Only what can be had again or is never read: pip's download cache, the Hugging Face download
chunk cache (xet), model revisions no name points at any more, full-size (fp32) weight files
beside their fp16 copies (on an NVIDIA card the app loads the fp16 ones, and they also serve
fp32), and the app's own leftovers (half-written update files, set-aside logs, old icons).
The models the app uses are never removed here; another model in the cache is removed only
when the person presses its own button.
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

WEIGHTS = (".safetensors", ".bin", ".ckpt", ".pt", ".pth")


def has_nvidia_card() -> bool:
    """An NVIDIA card is there (its driver's nvidia-smi answers): the app then loads fp16 files.
    Asked without torch, so this process does not take memory on the card."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False
    try:
        return subprocess.run([exe, "-L"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def card_memory_gb() -> float:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return 0.0
    try:
        out = subprocess.run([exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0.0


def card_name() -> str:
    """The NVIDIA card's name from its driver (nvidia-smi), "" without one."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return ""
    try:
        out = subprocess.run([exe, "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0].strip() if out.returncode == 0 and out.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def used_models(cached: set[str]) -> set[str]:
    """The Hugging Face repositories the app reads on this computer."""
    import local_ai
    import meaning

    used = {local_ai.CONTROLNET_MODEL, local_ai.POSE_MODEL, local_ai.FACE_ID[0], local_ai.edit_model(),
            local_ai.translate_model(),
            meaning.MODEL}
    gen = os.environ.get("LOCAL_GEN_MODEL", "").strip()
    mem = card_memory_gb()
    used.add(gen or ("stabilityai/sdxl-turbo" if mem >= 6 else "stabilityai/sd-turbo"))
    # The fill-in model: the best one here (the app takes the first it has), else all of them.
    here = [m for m in local_ai.inpaint_models() if m in cached]
    used.update(here[:1] or local_ai.inpaint_models())
    return used


def _size(path: str) -> int:
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for base, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError:
                pass
    return total


def pip_cache() -> str:
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "cache", "dir"], capture_output=True, text=True, timeout=60)
        path = out.stdout.strip().splitlines()[-1] if out.returncode == 0 and out.stdout.strip() else ""
    except (OSError, subprocess.SubprocessError):
        path = ""
    return path if path and os.path.isdir(path) else ""


def xet_cache() -> str:
    try:
        from huggingface_hub import constants
    except ImportError:
        return ""
    path = getattr(constants, "HF_XET_CACHE", "") or os.path.join(constants.HF_HOME, "xet")
    return path if os.path.isdir(path) else ""


def leftovers() -> list[str]:
    found = glob.glob(os.path.join(ROOT, "**", "*.update-tmp"), recursive=True)
    found += glob.glob(os.path.join(HERE, "*.1.log"))
    # Desktop icon pictures: the newest numbered one is the shortcut's (see launch.WIN_ICON).
    icons = glob.glob(os.path.join(HERE, ".app-icon*.ico"))

    def number(path: str) -> int:
        digits = os.path.basename(path)[len(".app-icon-"):-len(".ico")]
        return int(digits) if digits.isdigit() else -1

    newest = max(icons, key=number, default="")
    found += [p for p in icons if p != newest or number(p) < 0]
    return [p for p in found if os.path.isfile(p)]


def _scan() -> Any:
    try:
        from huggingface_hub import scan_cache_dir

        return scan_cache_dir()
    except Exception:  # no cache yet
        return None


def detached(scan: Any) -> list[Any]:
    """Revisions no branch or tag points at: an older download of a model that was updated."""
    if scan is None:
        return []
    return [rev for repo in scan.repos for rev in repo.revisions if not rev.refs]


def full_size_copies(scan: Any, nvidia: bool) -> list[Any]:
    """Weight files beside an fp16 copy of themselves (unet/x.safetensors beside
    unet/x.fp16.safetensors): with an NVIDIA card the app loads the fp16 ones."""
    if scan is None or not nvidia:
        return []
    found = []
    for repo in scan.repos:
        for rev in repo.revisions:
            names = {str(f.file_path.relative_to(rev.snapshot_path)).replace("\\", "/") for f in rev.files}
            for f in rev.files:
                name = str(f.file_path.relative_to(rev.snapshot_path)).replace("\\", "/")
                stem, ext = os.path.splitext(name)
                if ext in WEIGHTS and not stem.endswith(".fp16") and f"{stem}.fp16{ext}" in names:
                    found.append(f)
    return found


def report() -> dict[str, Any]:
    scan = _scan()
    nvidia = has_nvidia_card()
    pip, xet = pip_cache(), xet_cache()
    copies = full_size_copies(scan, nvidia)
    old = detached(scan)
    cached = {r.repo_id for r in scan.repos} if scan else set()
    used = used_models(cached)
    try:
        from huggingface_hub import constants

        home = constants.HF_HOME
    except ImportError:
        home = ""
    items = [
        {"key": "pip", "label": "Paket indirme artıkları (pip)", "bytes": _size(pip) if pip else 0},
        {"key": "xet", "label": "Model indirme parçaları", "bytes": _size(xet) if xet else 0},
        {"key": "revisions", "label": "Modellerin eski sürümleri", "bytes": sum(r.size_on_disk for r in old)},
        {"key": "copies", "label": "fp16 kopyası olan büyük (fp32) model dosyaları", "bytes": sum(f.size_on_disk for f in copies)},
        {"key": "leftovers", "label": "Uygulamanın kendi artıkları", "bytes": sum(_size(p) for p in leftovers())},
    ]
    models = sorted(
        ({"id": r.repo_id, "bytes": r.size_on_disk, "used": r.repo_id in used} for r in (scan.repos if scan else ())),
        key=lambda m: -m["bytes"],
    )
    disk = home or HERE
    while disk and not os.path.exists(disk):
        disk = os.path.dirname(disk)
    try:
        free = shutil.disk_usage(disk or HERE).free
    except OSError:
        free = 0
    return {"items": items, "models": models, "hf_home": home, "free": free}


def _remove(path: str) -> int:
    size = _size(path)
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    except OSError:
        return 0
    return size


def _remove_files(files: list[Any], scan: Any) -> int:
    """Removes snapshot files and, with symlinks, their blobs when nothing else points at them."""
    gone = {str(f.file_path) for f in files}
    kept_blobs = {
        str(f.blob_path) for repo in scan.repos for rev in repo.revisions for f in rev.files if str(f.file_path) not in gone
    }
    freed = 0
    for f in files:
        blob, link = str(f.blob_path), str(f.file_path)
        size = f.size_on_disk
        try:
            os.remove(link)
        except OSError:
            continue
        if blob != link and blob not in kept_blobs and os.path.exists(blob):
            try:
                os.remove(blob)
            except OSError:
                pass
        freed += size
    return freed


def clean() -> dict[str, Any]:
    """Takes away everything report() lists as items; returns the bytes freed."""
    freed = 0
    pip = pip_cache()
    if pip:
        before = _size(pip)
        try:
            subprocess.run([sys.executable, "-m", "pip", "cache", "purge"], capture_output=True, timeout=300)
        except (OSError, subprocess.SubprocessError):
            pass
        freed += max(0, before - _size(pip))
    xet = xet_cache()
    if xet:
        freed += _remove(xet)
    scan = _scan()
    old = detached(scan)
    if old:
        strategy = scan.delete_revisions(*(r.commit_hash for r in old))
        freed += strategy.expected_freed_size
        strategy.execute()
        scan = _scan()
    copies = full_size_copies(scan, has_nvidia_card())
    if copies:
        freed += _remove_files(copies, scan)
    for path in leftovers():
        freed += _remove(path)
    return {"freed": freed, **report()}


def delete_model(repo_id: str) -> int:
    """Removes one model the app does not use; ValueError for one it uses or does not have."""
    scan = _scan()
    repo = next((r for r in (scan.repos if scan else ()) if r.repo_id == repo_id), None)
    if repo is None:
        raise ValueError("bu model bilgisayarda yok")
    if repo_id in used_models({r.repo_id for r in scan.repos}):
        raise ValueError("bu modeli uygulama kullanıyor; silinirse yeniden indirilir")
    size = repo.size_on_disk
    shutil.rmtree(repo.repo_path, ignore_errors=True)
    return size
