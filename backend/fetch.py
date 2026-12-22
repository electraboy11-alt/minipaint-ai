"""Fetching a model file once: tried again when the connection breaks, carried on from where
it stopped (the part already here is kept as NAME.part), told in percent, and kept only when its
checksum is right."""

from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from typing import Callable

TRIES = 3  # a broken connection is tried again, this many tries in all
WAIT = 2.0  # seconds before the second try; doubled before each next one
STEP = 10  # percent between two progress notes
CHUNK = 1 << 20


class FetchError(RuntimeError):
    """The file could not be fetched (broken: False) or came out wrong (broken: True)."""

    def __init__(self, message: str, broken: bool) -> None:
        super().__init__(message)
        self.broken = broken


def fetch(url: str, dest: str, sha: str, size: int, note: Callable[[str], None] | None = None) -> None:
    """dest fetched from url; it appears only once its sha256 is `sha`. size: the file's size in
    bytes, for the percent told to note."""
    name = os.path.basename(dest)
    part = dest + ".part"
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    last: OSError | None = None
    for attempt in range(TRIES):
        if attempt:
            time.sleep(WAIT * 2 ** (attempt - 1))
        try:
            _fetch_once(url, part, size, name, note)
            break
        except OSError as e:  # the part fetched so far stays, the next try carries on from it
            last = e
    else:
        raise FetchError(f"{name}: {last}", broken=False) from last
    if _sha256(part) != sha:
        _remove(part)
        raise FetchError(f"{name}: checksum", broken=True)
    os.replace(part, dest)


def _fetch_once(url: str, part: str, size: int, name: str, note: Callable[[str], None] | None) -> None:
    have = os.path.getsize(part) if os.path.isfile(part) else 0
    if have >= size > 0:  # as long as the whole file or longer, yet not the file: begun again
        _remove(part)
        have = 0
    headers = {"User-Agent": "meme-atolyesi"}
    if have:
        headers["Range"] = f"bytes={have}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        if have and getattr(r, "status", 200) != 206:  # the server sends the whole file again
            have = 0
        told = have * 100 // size // STEP if size > 0 else 0
        with open(part, "ab" if have else "wb") as out:
            while chunk := r.read(CHUNK):
                out.write(chunk)
                have += len(chunk)
                if note and size > 0 and min(100, have * 100 // size) // STEP > told:
                    told = min(100, have * 100 // size) // STEP
                    note(f"{name} indiriliyor: %{told * STEP}")


def _sha256(file: str) -> str:
    digest = hashlib.sha256()
    with open(file, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _remove(file: str) -> None:
    try:
        os.remove(file)
    except OSError:
        pass
