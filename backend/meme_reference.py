"""A reference picture the user picked on the web, taken onto this computer (web reference,
stage 2): only the one the user asked for (a direct picture link they gave, or a YouTube
video's own thumbnail through YouTube's oEmbed), never one the brain names by itself.

Guarded against being turned on this computer or its network (SSRF): https only, on the
standard port, no name or password in the link; the host's addresses looked up once and all of
them public (not this computer, the home network, link-local, multicast or a cloud's metadata
address), and the connection made to the address checked (no second lookup that could answer
otherwise); redirects not followed by themselves but each checked the same way, at most
MAX_REDIRECTS; no cookies or other session sent; a time limit; at most MAX_BYTES read; only a
PNG, JPEG or WebP whose first bytes say so too (no SVG, HTML or script), at most MAX_PIXELS,
made at most SIDE pixels on its longer side. Nothing is written to disk; the picture is
given back to the page, which keeps it in memory only.

fetch(url) -> PNG bytes; youtube(page) -> PNG bytes; FetchError (Turkish) otherwise."""

from __future__ import annotations

import io
import ipaddress
import json
import socket
import ssl
import time
from typing import Any, Callable
from urllib.parse import quote, urljoin, urlsplit

MAX_BYTES = 10 * 1024 * 1024
MAX_JSON = 64 * 1024
MAX_PIXELS = 40_000_000  # a picture says its size before it is decoded: a bigger one is refused
SIDE = 512
MAX_REDIRECTS = 3
TIMEOUT = 10.0  # seconds for each wait, and in all
TYPES = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
YOUTUBE = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"}
OEMBED = "https://www.youtube.com/oembed?format=json&url="
THUMBNAILS = {"i.ytimg.com"}
HEADERS = {"User-Agent": "meme-atolyesi", "Accept-Encoding": "identity"}


class FetchError(Exception):
    """The picture could not be taken; the message is Turkish, for the user."""


def _resolve(host: str) -> list[str]:
    try:
        return sorted({info[4][0] for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)})
    except OSError:
        raise FetchError("bu adres bulunamadı") from None


def _open(address: str, host: str, path: str, headers: dict[str, str], timeout: float) -> tuple[int, dict[str, str], Any]:
    """GET https://host/path made to `address` (checked), the certificate checked for `host`:
    (status, headers in lower case, the response to read)."""
    import http.client

    class Pinned(http.client.HTTPSConnection):
        def connect(self) -> None:
            raw = socket.create_connection((address, 443), timeout=timeout)
            self.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host)

    connection = Pinned(host, 443, timeout=timeout)
    connection.request("GET", path, headers=headers)
    response = connection.getresponse()
    return response.status, {k.lower(): v for k, v in response.getheaders()}, response


def _public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def _checked(url: str) -> tuple[str, str]:
    """(host, path with query) of a link that may be fetched; FetchError otherwise."""
    if not isinstance(url, str) or len(url) > 2000 or any(c in url for c in "\r\n\t "):
        raise FetchError("geçersiz bağlantı")
    parts = urlsplit(url.strip())
    if parts.scheme != "https":
        raise FetchError("yalnızca https:// ile başlayan bağlantılar alınır")
    if parts.username is not None or parts.password is not None:
        raise FetchError("kullanıcı adı ya da şifre içeren bağlantılar alınmaz")
    try:
        port = parts.port
    except ValueError:
        raise FetchError("geçersiz bağlantı") from None
    if port not in (None, 443):
        raise FetchError("yalnızca standart https bağlantıları alınır")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host or host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan", ".home")):
        raise FetchError("bu bilgisayardaki ya da yerel ağdaki adresler alınmaz")
    return host, (parts.path or "/") + (f"?{parts.query}" if parts.query else "")


def _address(host: str, resolve: Callable[[str], list[str]]) -> str:
    """The one address to connect to: every address the host has must be public (a name
    pointing to the home network or this computer, even beside a public one, is refused)."""
    try:
        addresses = [host] if ipaddress.ip_address(host.strip("[]")) else []
    except ValueError:
        addresses = resolve(host)
    if not addresses:
        raise FetchError("bu adres bulunamadı")
    for address in addresses:
        try:
            public = _public(address.strip("[]"))
        except ValueError:
            public = False
        if not public:
            raise FetchError("bu bilgisayardaki ya da yerel ağdaki adresler alınmaz")
    return addresses[0].strip("[]")


def _get(url: str, kinds: dict[str, Any], limit: int, resolve: Callable[[str], list[str]] | None = None,
         opener: Callable[..., tuple[int, dict[str, str], Any]] | None = None) -> tuple[str, bytes]:
    """(its type, its bytes) of `url`, redirects each checked; its type one of `kinds`."""
    resolve, opener = resolve or _resolve, opener or _open
    deadline = time.monotonic() + TIMEOUT
    for _ in range(MAX_REDIRECTS + 1):
        host, path = _checked(url)
        address = _address(host, resolve)
        left = deadline - time.monotonic()
        if left <= 0:
            raise FetchError("süre doldu")
        try:
            status, headers, body = opener(address, host, path, {**HEADERS, "Accept": ", ".join(kinds)}, left)
        except FetchError:
            raise
        except (OSError, ssl.SSLError, ValueError) as e:
            raise FetchError("bağlantı kurulamadı ya da süre doldu" + (" (sertifika geçersiz)" if isinstance(e, ssl.SSLError) else "")) from None
        if status in (301, 302, 303, 307, 308):
            where = headers.get("location", "")
            if not where:
                raise FetchError("yönlendirme adresi yok")
            url = urljoin(url, where)
            continue
        if status != 200:
            raise FetchError(f"sunucu {status} döndü")
        kind = headers.get("content-type", "").split(";")[0].strip().lower()
        if kind not in kinds:
            raise FetchError("bu bir PNG, JPEG ya da WebP görsel değil" if kinds is TYPES else "beklenmeyen yanıt türü")
        size = headers.get("content-length", "")
        if size.isdigit() and int(size) > limit:
            raise FetchError("dosya çok büyük")
        data = bytearray()
        while len(data) <= limit:
            if time.monotonic() > deadline:
                raise FetchError("süre doldu")
            try:
                chunk = body.read(min(65536, limit + 1 - len(data)))
            except (OSError, ValueError):
                raise FetchError("bağlantı kurulamadı ya da süre doldu") from None
            if not chunk:
                break
            data += chunk
        if len(data) > limit:
            raise FetchError("dosya çok büyük")
        return kind, bytes(data)
    raise FetchError("çok fazla yönlendirme")


def _signature(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def picture(kind: str, data: bytes) -> bytes:
    """The picture (as said and as its first bytes say) made at most SIDE pixels, as PNG."""
    from PIL import Image

    if _signature(data) != TYPES.get(kind):
        raise FetchError("dosyanın içeriği söylenen görsel türü değil")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format != TYPES[kind]:
            raise FetchError("dosyanın içeriği söylenen görsel türü değil")
        if img.width * img.height > MAX_PIXELS:
            raise FetchError("görsel çok büyük")
        img.draft("RGB", (SIDE, SIDE))
        img = img.convert("RGB")
    except FetchError:
        raise
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        raise FetchError("görsel açılamadı") from None
    img.thumbnail((SIDE, SIDE))
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def fetch(url: str, resolve: Callable[[str], list[str]] | None = None,
          opener: Callable[..., tuple[int, dict[str, str], Any]] | None = None) -> bytes:
    """The picture at `url` (a direct picture link the user gave), as a small PNG."""
    kind, data = _get(url, TYPES, MAX_BYTES, resolve, opener)
    return picture(kind, data)


def youtube(page: str, resolve: Callable[[str], list[str]] | None = None,
            opener: Callable[..., tuple[int, dict[str, str], Any]] | None = None) -> bytes:
    """A YouTube video's own thumbnail, as YouTube's oEmbed gives it (no key, no video)."""
    host, _ = _checked(page)
    if host not in YOUTUBE:
        raise FetchError("bu bir YouTube bağlantısı değil")
    _, data = _get(OEMBED + quote(page, safe=""), {"application/json": None}, MAX_JSON, resolve, opener)
    try:
        thumbnail = str(json.loads(data.decode("utf-8")).get("thumbnail_url") or "")
    except (ValueError, AttributeError):
        raise FetchError("YouTube yanıtı okunamadı") from None
    if _checked(thumbnail)[0] not in THUMBNAILS:
        raise FetchError("YouTube küçük görseli beklenen yerde değil")
    return fetch(thumbnail, resolve, opener)


def is_youtube(url: str) -> bool:
    try:
        return _checked(url)[0] in YOUTUBE
    except FetchError:
        return False
