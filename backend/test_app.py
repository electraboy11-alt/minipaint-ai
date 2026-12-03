"""Backend tests. The OpenAI client is replaced by a fake: no network, no cost."""

import io
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as backend


def png(w: int, h: int, mode: str = "RGBA") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (w, h)).save(buf, format="PNG")
    return buf.getvalue()


class FakeImages:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def _reply(self):
        return SimpleNamespace(data=[SimpleNamespace(b64_json="QUJD")])

    def generate(self, **kw):
        self.calls.append(("generate", kw))
        return self._reply()

    def edit(self, **kw):
        self.calls.append(("edit", kw))
        return self._reply()


@pytest.fixture
def fake():
    images = FakeImages()
    backend.app.state.client_factory = lambda: SimpleNamespace(images=images)
    yield images
    backend.app.state.client_factory = backend.default_client


client = TestClient(backend.app)


def test_generate_returns_the_image(fake):
    r = client.post("/api/generate", json={"prompt": "a cat in sunglasses"})
    assert r.status_code == 200 and r.json()["image"]
    assert fake.calls[0][0] == "generate"


def test_edit_sends_image_and_mask(fake):
    files = {"image": ("i.png", png(8, 8), "image/png"), "mask": ("m.png", png(8, 8), "image/png")}
    r = client.post("/api/edit", data={"prompt": "add a hat"}, files=files)
    assert r.status_code == 200
    kind, kw = fake.calls[0]
    assert kind == "edit" and "mask" in kw and "image" in kw


def test_mask_of_another_size_is_refused(fake):
    files = {"image": ("i.png", png(8, 8), "image/png"), "mask": ("m.png", png(4, 8), "image/png")}
    assert client.post("/api/edit", data={"prompt": "x"}, files=files).status_code == 422
    assert not fake.calls


def test_mask_without_alpha_is_refused(fake):
    files = {"image": ("i.png", png(8, 8), "image/png"), "mask": ("m.png", png(8, 8, "RGB"), "image/png")}
    assert client.post("/api/edit", data={"prompt": "x"}, files=files).status_code == 422


def test_non_png_and_empty_prompt_are_refused(fake):
    jpg = io.BytesIO()
    Image.new("RGB", (8, 8)).save(jpg, format="JPEG")
    files = {"image": ("i.jpg", jpg.getvalue(), "image/jpeg")}
    assert client.post("/api/edit", data={"prompt": "x"}, files=files).status_code == 422
    assert client.post("/api/generate", json={"prompt": "   "}).status_code == 422
    assert not fake.calls


def test_missing_key_is_reported_not_faked(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    r = client.post("/api/generate", json={"prompt": "a dog"})
    assert r.status_code == 503 and "OPENAI_API_KEY" in r.json()["detail"]


def test_service_errors_become_502():
    def boom(**_):
        raise RuntimeError("quota exceeded")

    backend.app.state.client_factory = lambda: SimpleNamespace(images=SimpleNamespace(generate=boom))
    try:
        r = client.post("/api/generate", json={"prompt": "a dog"})
        assert r.status_code == 502 and "quota" in r.json()["detail"]
    finally:
        backend.app.state.client_factory = backend.default_client


def test_pages_are_served_but_not_the_secrets():
    assert client.get("/meme.html").status_code == 200
    assert client.get("/src/meme-app/meme.js").status_code == 200
    for path in ["/backend/.env", "/.env", "/app.py", "/backend/app.py", "/package.json", "/dist/../backend/.env", "/src/js/config.js"]:
        assert client.get(path).status_code == 404, path
