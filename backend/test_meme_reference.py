"""meme_reference: only the asked-for picture, guarded (SSRF, type, size); no network here:
a pretend name lookup and pretend servers."""

import io
import json
import os
import socket

import pytest
from PIL import Image

import meme_reference as ref

PUBLIC = "93.184.216.34"


def png(size=(64, 48), colour=(200, 30, 30)):
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, format="PNG")
    return out.getvalue()


class Body:
    def __init__(self, data):
        self.data = io.BytesIO(data)

    def read(self, n):
        return self.data.read(n)


class Web:
    """Pretend servers: {url: (status, headers, bytes)}; names: {host: [addresses]}. Keeps what
    was asked: (address connected to, host, path, headers)."""

    def __init__(self, pages, names=None):
        self.pages, self.names, self.asked = pages, names or {}, []

    def resolve(self, host):
        return self.names.get(host, [PUBLIC])

    def open(self, address, host, path, headers, timeout):
        self.asked.append((address, host, path, dict(headers)))
        status, head, data = self.pages[f"https://{host}{path}"]
        return status, {k.lower(): v for k, v in head.items()}, Body(data)

    def fetch(self, url):
        return ref.fetch(url, self.resolve, self.open)


def picture(status=200, kind="image/png", data=None, **head):
    return status, {"Content-Type": kind, **head}, png() if data is None else data


@pytest.mark.parametrize("url", ["http://example.com/a.png", "file:///C:/Users/x/foto.jpg", "data:image/png;base64,AAAA",
                                 "javascript:alert(1)", "ftp://example.com/a.png", "https://user:pass@example.com/a.png",
                                 "https://example.com:8443/a.png", "https://localhost/a.png", "https://router.local/a.png",
                                 "https://127.0.0.1/a.png", "https://10.0.0.5/a.png", "https://192.168.1.1/a.png",
                                 "https://169.254.169.254/latest/meta-data", "https://[::1]/a.png", "https://[fd00::1]/a.png",
                                 "https://[::ffff:127.0.0.1]/a.png", "https://224.0.0.1/a.png", "https://example.com/a b.png"])
def test_a_link_that_is_not_a_public_https_address_is_refused_before_any_connection(url):
    web = Web({})
    with pytest.raises(ref.FetchError):
        web.fetch(url)
    assert web.asked == []


@pytest.mark.parametrize("addresses", [["127.0.0.1"], ["10.1.2.3"], ["169.254.169.254"], ["::1"], [PUBLIC, "192.168.0.10"]])
def test_a_name_that_points_into_this_computer_or_its_network_is_refused(addresses):
    web = Web({"https://sneaky.example/a.png": picture()}, {"sneaky.example": addresses})
    with pytest.raises(ref.FetchError, match="yerel ağ"):
        web.fetch("https://sneaky.example/a.png")
    assert web.asked == []


def test_the_picture_comes_small_from_the_address_checked_with_no_session_sent():
    big = png((1600, 900))
    web = Web({"https://cdn.example/m/drake.png?x=1": picture(data=big)}, {"cdn.example": [PUBLIC]})
    out = Image.open(io.BytesIO(web.fetch("https://cdn.example/m/drake.png?x=1")))
    assert out.format == "PNG" and max(out.size) == ref.SIDE and out.size[0] > out.size[1]
    address, host, path, headers = web.asked[0]
    assert (address, host, path) == (PUBLIC, "cdn.example", "/m/drake.png?x=1")  # connected where it was checked
    assert not {"cookie", "authorization"} & {k.lower() for k in headers}


def test_each_redirect_is_checked_again_and_their_number_is_limited():
    web = Web({"https://a.example/p.png": (302, {"Location": "https://inside.example/p.png"}, b"")},
              {"inside.example": ["10.0.0.7"]})
    with pytest.raises(ref.FetchError, match="yerel ağ"):
        web.fetch("https://a.example/p.png")
    assert [a[1] for a in web.asked] == ["a.example"]  # never connected to the inside one
    web = Web({"https://a.example/p.png": (301, {"Location": "http://a.example/p.png"}, b"")})
    with pytest.raises(ref.FetchError, match="https"):
        web.fetch("https://a.example/p.png")
    hops = {f"https://a.example/{n}": (307, {"Location": f"/{n + 1}"}, b"") for n in range(ref.MAX_REDIRECTS + 1)}
    with pytest.raises(ref.FetchError, match="yönlendirme"):
        Web(hops).fetch("https://a.example/0")
    hops[f"https://a.example/{ref.MAX_REDIRECTS}"] = picture()  # as many as allowed: taken
    assert Web(hops).fetch("https://a.example/0")


@pytest.mark.parametrize("kind,data", [("text/html", b"<html><script>x</script></html>"), ("image/svg+xml", b"<svg/>"),
                                       ("image/gif", b"GIF89a"), ("image/png", b"<html>not a png</html>"),
                                       ("image/jpeg", png())])
def test_only_a_png_jpeg_or_webp_that_is_what_it_says_is_taken(kind, data):
    with pytest.raises(ref.FetchError):
        Web({"https://a.example/x": picture(kind=kind, data=data)}).fetch("https://a.example/x")


def test_too_many_bytes_or_pixels_are_refused(monkeypatch):
    monkeypatch.setattr(ref, "MAX_BYTES", 1000)
    with pytest.raises(ref.FetchError, match="büyük"):  # said in advance
        Web({"https://a.example/x": picture(data=png(), **{"Content-Length": "5000"})}).fetch("https://a.example/x")
    noisy = io.BytesIO()
    Image.frombytes("L", (200, 200), os.urandom(40000)).save(noisy, format="PNG")  # does not shrink
    with pytest.raises(ref.FetchError, match="büyük"):  # not said: counted while read
        Web({"https://a.example/x": picture(data=noisy.getvalue())}).fetch("https://a.example/x")
    monkeypatch.setattr(ref, "MAX_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr(ref, "MAX_PIXELS", 64 * 47)  # one row more than allowed: not decoded
    with pytest.raises(ref.FetchError, match="büyük"):
        Web({"https://a.example/x": picture()}).fetch("https://a.example/x")


def test_a_server_that_does_not_answer_in_time_is_a_plain_error():
    class Slow(Web):
        def open(self, *a):
            raise socket.timeout("timed out")

    with pytest.raises(ref.FetchError, match="süre"):
        Slow({}).fetch("https://a.example/x.png")


def test_a_youtube_video_gives_its_own_thumbnail_through_oembed_and_nothing_else():
    page = "https://www.youtube.com/watch?v=abc123"
    oembed = "https://www.youtube.com/oembed?format=json&url=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3Dabc123"
    answer = lambda thumb: (200, {"Content-Type": "application/json"}, json.dumps({"thumbnail_url": thumb}).encode())
    web = Web({oembed: answer("https://i.ytimg.com/vi/abc123/hqdefault.jpg"),
               "https://i.ytimg.com/vi/abc123/hqdefault.jpg": picture(kind="image/png")})
    assert Image.open(io.BytesIO(ref.youtube(page, web.resolve, web.open))).format == "PNG"
    assert [a[1] for a in web.asked] == ["www.youtube.com", "i.ytimg.com"]
    web = Web({oembed: answer("https://evil.example/x.png")})
    with pytest.raises(ref.FetchError, match="YouTube"):
        ref.youtube(page, web.resolve, web.open)
    with pytest.raises(ref.FetchError, match="YouTube"):
        ref.youtube("https://example.com/watch?v=abc123", web.resolve, web.open)
    assert ref.is_youtube(page) and not ref.is_youtube("https://example.com/a.png")
