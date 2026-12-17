"""The lists the user keeps on this computer (tools.json, recipes.json): read, changed under a
lock, and written whole or not at all (a new file put in place of the old one), so a write
cut short (the app closed, the disk full) leaves the old list as it was. A file that cannot be
read is never written over: saving then fails and the file is left for the user to look at
(before, an unreadable list read as empty and the next save kept only the new item).

Each kept item also says what it is (`about`): its version, who made it, where its code comes
from and under which licence, and how far it is tested. These are told to the user; nothing
from a photo goes in them."""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable
from typing import Any

OWNERS = ("project", "user_saved")
SOURCES = ("original_project", "generated_local", "third_party_verified")
LICENSES = ("project", "verified", "unclear", "not_applicable")
TESTS = ("untested", "unit_tested", "benchmarked")
MAX_VERSION = 999
MAX_NOTES = 200

_lock = threading.Lock()


class Unreadable(OSError):
    """The file is there but is not a list this app wrote: it is not written over."""


class Exists(ValueError):
    """An item of that name is kept already: the user chooses to update it or keep both."""

    def __init__(self, rid: str, name: str) -> None:
        super().__init__(f"“{name}” adında kayıtlı bir tane var: güncellensin mi, yoksa yenisi başka adla mı kaydedilsin?")
        self.rid = rid
        self.name = name


def slug(name: str, empty: str) -> str:
    """`name` as an id: lowercase ASCII letters, digits and dashes (Turkish letters folded)."""
    folded = name.lower().translate(str.maketrans("çğıöşüâî", "cgiosuai"))
    return re.sub(r"[^a-z0-9]+", "-", folded).strip("-")[:40] or empty


def load(path: str) -> list[Any]:
    """The list in `path`; [] when there is no file; Unreadable when it is there but broken."""
    try:
        with open(path, encoding="utf-8") as f:
            kept = json.load(f)
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as e:
        raise Unreadable(f"{os.path.basename(path)} okunamadı, üzerine yazılmadı (dosyayı kontrol et): {e}") from e
    if not isinstance(kept, list):
        raise Unreadable(f"{os.path.basename(path)} beklenen biçimde değil, üzerine yazılmadı (dosyayı kontrol et)")
    return kept


def load_quietly(path: str) -> list[Any]:
    """The list in `path`, or [] when there is none or it cannot be read (for showing it)."""
    try:
        return load(path)
    except Unreadable:
        return []


def write(path: str, items: list[Any]) -> None:
    """`items` written to `path` whole: a new file next to it, then put in its place."""
    part = f"{path}.{os.getpid()}.{threading.get_ident()}.yeni"
    try:
        with open(part, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def change(path: str, how: Callable[[list[Any]], tuple[list[Any], Any]]) -> Any:
    """The list in `path` changed by `how` (list -> (new list, answer)) under one lock and
    written whole (not when `how` gives the same list back); returns the answer. A broken
    file stops it (Unreadable), unchanged."""
    with _lock:
        kept = load(path)
        items, answer = how(kept)
        if items is not kept:  # the same list back: nothing changed, nothing written
            write(path, items)
        return answer


def about(item: dict[str, Any], owner: str = "user_saved", source: str = "generated_local") -> dict[str, Any]:
    """What a kept item is, each value one of the known ones: version, owner, source,
    license_status, test_status (and source_url, license_name, notes when given). A third
    party's code counts only with its licence checked: its name and an https link to it;
    otherwise it is refused (ValueError), never run."""
    def pick(key: str, known: tuple[str, ...], default: str) -> str:
        value = item.get(key)
        return value if isinstance(value, str) and value in known else default

    version = item.get("version")
    out = {
        "version": version if isinstance(version, int) and not isinstance(version, bool) and 1 <= version <= MAX_VERSION else 1,
        "owner": pick("owner", OWNERS, owner),
        "source": pick("source", SOURCES, source),
        "license_status": pick("license_status", LICENSES, "project" if source != "third_party_verified" else "unclear"),
        "test_status": pick("test_status", TESTS, "untested"),
    }
    url = " ".join(str(item.get("source_url") or "").split())[:300]
    licence = " ".join(str(item.get("license_name") or "").split())[:60]
    if out["license_status"] == "verified" and not (url.startswith("https://") and licence):
        out["license_status"] = "unclear"  # verified only with what it was checked against
    if out["source"] == "third_party_verified" and out["license_status"] != "verified":
        raise ValueError("başka birinin kodu: lisansı (adı ve https bağlantısı) doğrulanmadan kullanılmaz")
    if url.startswith("https://"):
        out["source_url"] = url
    if licence:
        out["license_name"] = licence
    notes = " ".join(str(item.get("notes") or "").split())[:MAX_NOTES]
    if notes:
        out["notes"] = notes
    return out
