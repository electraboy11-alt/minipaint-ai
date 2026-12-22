"""Backend tests. The models on this computer are replaced by a fake: no network, no model."""

import io
import os
import re
import sys
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as backend


def png(w: int, h: int, mode: str = "RGBA") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, (w, h)).save(buf, format="PNG")
    return buf.getvalue()


client = TestClient(backend.app)
# A developer's own backend/.env must not change the tests.
backend.app.state.env_path = None


def test_pages_are_served_but_not_the_secrets():
    assert client.get("/meme.html").status_code == 200
    assert client.get("/src/meme-app/meme.js").status_code == 200
    for path in ["/backend/.env", "/.env", "/app.py", "/backend/app.py", "/package.json", "/dist/../backend/.env", "/src/js/config.js"]:
        assert client.get(path).status_code == 404, path


class FakeLocal:
    """Stands in for local_ai: records calls, returns a 4x2 PNG."""

    def __init__(self, ready: bool = True) -> None:
        self.ready = ready
        self.calls: list[tuple] = []

    def available(self) -> bool:
        return self.ready

    def describe(self) -> dict:
        return {"ready": self.ready, "device": "cuda" if self.ready else None, "model": "m" if self.ready else None}

    def generate(self, prompt, size):
        self.calls.append(("generate", prompt, size))
        return png(4, 2)

    def edit(self, prompt, image, mask, strength=None, lines=False, keep_print=False):
        self.calls.append(("edit", prompt, image.size, mask is not None))
        return png(*image.size)

    def swap(self, image, face, everyone=False, mode="swap", person=None, source_person=None, both=False,
             adjust=None, preview=False, more=None, hair="", hair_photo=None, edit_prompt="", keep_hair=False):
        self.calls.append(("swap", image.size, face and face.size, everyone, mode, person, source_person, both))
        self.edit_prompt = edit_prompt
        self.keep_hair = keep_hair
        if edit_prompt:
            return png(*image.size), "photo of a person, " + edit_prompt, []
        self.adjusted = (adjust, preview)
        self.more, self.hair = [m.size for m in more or []], hair
        self.hair_photo = hair_photo and hair_photo.size
        if face and face.size == (1, 1):
            raise RuntimeError("Blocked: yüz fotoğrafında yüz bulamadım")
        if more:
            return png(*image.size), "", ["Yüz fotoğrafı karanlık."]
        return png(*image.size)

    def express(self, image, expression, person=None, level=""):
        self.calls.append(("expression", image.size, expression, person, level))
        return png(*image.size)

    def meaning(self, text):
        self.calls.append(("meaning", text))
        if text == "çök":
            raise RuntimeError("worker died")
        return {"route": "kasli", "say": "kaslı yap", "score": 0.93}

    def erase(self, image, mask, where="all"):
        self.calls.append(("erase", image.size, mask is not None, where))
        return png(*image.size)

    def sharpen(self, image):
        self.calls.append(("sharpen", image.size))
        return png(image.width * 2, image.height * 2)


@pytest.fixture
def local():
    engine = FakeLocal()
    backend.app.state.local = engine
    yield engine
    backend.app.state.local = backend.local_client


def test_images_are_made_here_and_edits_are_checked_first(local):
    assert client.post("/api/generate", json={"prompt": "a cat"}).json()["image"]
    files = {"image": ("i.png", png(8, 6), "image/png"), "mask": ("m.png", png(8, 6), "image/png")}
    assert client.post("/api/edit", data={"prompt": "a hat"}, files=files).status_code == 200
    assert [c[0] for c in local.calls] == ["generate", "edit"] and local.calls[1][3]
    bad = [{"image": ("i.png", png(8, 8), "image/png"), "mask": ("m.png", png(4, 8), "image/png")},
           {"image": ("i.png", png(8, 8), "image/png"), "mask": ("m.png", png(8, 8, "RGB"), "image/png")}]
    jpg = io.BytesIO()
    Image.new("RGB", (8, 8)).save(jpg, format="JPEG")
    bad.append({"image": ("i.jpg", jpg.getvalue(), "image/jpeg")})
    for files in bad:
        assert client.post("/api/edit", data={"prompt": "x"}, files=files).status_code == 422
    assert client.post("/api/generate", json={"prompt": "   "}).status_code == 422
    assert len(local.calls) == 2


def test_an_old_openai_setting_changes_nothing_and_no_photo_can_reach_openai(local, tmp_path, monkeypatch):
    """The OpenAI path is gone: AI_PROVIDER=openai, in the environment or in backend/.env,
    still makes everything here, and no backend file can call OpenAI."""
    import pathlib

    monkeypatch.setenv("AI_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    env = tmp_path / ".env"
    env.write_text("AI_PROVIDER=openai\n")
    backend.app.state.env_path = str(env)
    try:
        assert client.get("/api/health").json()["provider"] == "local"
        image = ("i.png", png(8, 6), "image/png")
        assert client.post("/api/generate", json={"prompt": "a cat"}).status_code == 200
        assert client.post("/api/edit", data={"prompt": "a hat"}, files={"image": image}).status_code == 200
        assert client.post("/api/sharpen", files={"image": image}).status_code == 200
        assert client.post("/api/swap", files={"image": image, "face": ("f.png", png(4, 4), "image/png")}).status_code == 200
        assert client.post("/api/expression", files={"image": image}, data={"expression": "sleepy"}).status_code == 200
        assert client.post("/api/erase", files={"image": image}).status_code == 200
        assert client.post("/api/meaning", data={"text": "spor salonundan çıkmış gibi"}).json()["match"]
    finally:
        backend.app.state.env_path = None
    assert [c[0] for c in local.calls] == ["generate", "edit", "sharpen", "swap", "expression", "erase", "meaning"]
    here = pathlib.Path(backend.__file__).parent
    code = [p for p in here.glob("*.py") if not p.name.startswith("test_")]
    for path in code + [here / "requirements.txt", here / "requirements-local.txt"]:
        text = path.read_text(encoding="utf-8").lower()
        assert not re.search(r"^\s*(from openai\b|import openai\b|openai[<>=~ ]|openai$)", text, re.M), path.name
        assert "api.openai.com" not in text, path.name


def test_local_provider_without_packages_says_so(local):
    local.ready = False
    assert client.get("/api/health").json()["ready"] is False
    r = client.post("/api/generate", json={"prompt": "a cat"})
    assert r.status_code == 503 and "Yerel-Yapay-Zeka-Kur" in r.json()["detail"]
    assert not local.calls


def test_local_model_failure_becomes_502(local):
    def boom(*_):
        raise RuntimeError("CUDA out of memory")

    local.generate = boom
    r = client.post("/api/generate", json={"prompt": "a cat"})
    assert r.status_code == 502 and "belleği" in r.json()["detail"]


def test_a_local_failure_says_what_went_wrong_and_the_one_step_to_offer(local):
    # The page puts a button under the error from "action" (src/meme-app/ended.js fixFor).
    def failing(error):
        def fail(*_):
            raise error
        return fail

    cases = [
        (RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"), 502, "CUDA_OOM", "speed_fast"),
        (RuntimeError("Blocked: modelin güvenlik filtresi sonucu gizledi"), 422, "SAFETY_BLOCKED", "retry"),
        (RuntimeError("SwapError: yüz değiştirme modeli indirilemedi; internet bağlantını kontrol et"), 502,
         "MODEL_DOWNLOAD_FAILED", "retry"),
        (RuntimeError("worker died"), 502, "LOCAL_ERROR", "none"),
    ]
    for error, status, code, action in cases:
        local.generate = failing(error)
        j = client.post("/api/generate", json={"prompt": "a cat"}).json()
        assert (j["code"], j["action"]) == (code, action), error
        assert client.post("/api/generate", json={"prompt": "a cat"}).status_code == status
    # The words shown stay as they were.
    local.generate = failing(RuntimeError("Blocked: modelin güvenlik filtresi sonucu gizledi"))
    assert client.post("/api/generate", json={"prompt": "a cat"}).json()["detail"] == "modelin güvenlik filtresi sonucu gizledi"


def no_double_click(monkeypatch):
    """On Windows the setup opens its .bat (os.startfile): taken away, so a test that stands in
    for popen never starts the real setup on the computer running the tests."""
    monkeypatch.setattr(backend.app.state, "startfile", None, raising=False)


def test_setup_starts_only_from_the_apps_own_page(monkeypatch):
    started = []

    class Proc:
        def poll(self):
            return None

    no_double_click(monkeypatch)
    backend.app.state.popen = lambda cmd, **kw: started.append(cmd) or Proc()
    try:
        assert client.post("/api/local-setup", headers={"origin": "https://evil.example"}).status_code == 403
        assert not started
        own = TestClient(backend.app, base_url="http://localhost:8787")
        r = own.post("/api/local-setup", headers={"origin": "http://localhost:8787"})
        assert r.status_code == 200 and r.json()["running"] and started[0][1].endswith("setup_local_ai.py")
        # A second click while it runs does not start another one.
        own.post("/api/local-setup", headers={"origin": "http://localhost:8787"})
        assert len(started) == 1
    finally:
        backend.app.state.popen = backend.subprocess.Popen
        backend.app.state.setup = None


def test_setup_failure_is_reported_with_its_cause(monkeypatch):
    def broken(cmd, **kw):
        raise OSError("[WinError 6] The handle is invalid")

    no_double_click(monkeypatch)
    backend.app.state.popen = broken
    try:
        own = TestClient(backend.app, base_url="http://localhost:8787")
        r = own.post("/api/local-setup", headers={"origin": "http://localhost:8787"})
        assert r.status_code == 500 and "handle is invalid" in r.json()["detail"]
    finally:
        backend.app.state.popen = backend.subprocess.Popen
        backend.app.state.setup = None


def test_on_windows_the_setup_opens_the_bat_like_a_double_click(monkeypatch):
    opened = []

    def no_popen(*a, **k):
        raise AssertionError("a console child of the windowless app can fail")

    monkeypatch.setattr(backend.app.state, "startfile", opened.append, raising=False)
    monkeypatch.setattr(backend.app.state, "popen", no_popen, raising=False)
    monkeypatch.setattr(backend.os, "name", "nt")
    try:
        own = TestClient(backend.app, base_url="http://127.0.0.1:8787")
        assert own.post("/api/local-setup", headers={"origin": "http://127.0.0.1:8787"}).status_code == 200
    finally:
        backend.app.state.setup = None
    assert opened and opened[0].endswith("Yerel-Yapay-Zeka-Kur-Windows.bat")


def test_a_crashing_worker_is_reported_and_the_app_stays_up(tmp_path, monkeypatch):
    """A native crash in the models (graphics driver, memory) must not take the app down."""
    import local_client

    crasher = tmp_path / "crash.py"
    crasher.write_text("import faulthandler, sys\nsys.stdin.readline()\nfaulthandler._sigsegv()\n")
    monkeypatch.setattr(local_client, "WORKER", [str(crasher)])
    monkeypatch.setattr(local_client, "LOG", str(tmp_path / "worker.log"))
    monkeypatch.setattr(local_client, "available", lambda: True)
    monkeypatch.setenv("AI_PROVIDER", "local")
    r = client.post("/api/generate", json={"prompt": "a cat"})
    assert r.status_code == 502 and "çöktü" in r.json()["detail"]
    assert client.get("/api/health").status_code == 200
    # The next request starts a new worker instead of reusing the dead one.
    assert client.post("/api/generate", json={"prompt": "a cat"}).status_code == 502


def test_pages_are_not_kept_stale_by_the_browser():
    for path in ["/meme.html", "/src/meme-app/meme.js"]:
        assert client.get(path).headers["cache-control"] == "no-cache", path


def test_the_prompt_the_local_model_used_is_returned(local):
    local.generate = lambda prompt, size: (png(4, 2), "a cat wearing sunglasses")
    r = client.post("/api/generate", json={"prompt": "güneş gözlüklü bir kedi"})
    assert r.status_code == 200 and r.json()["prompt_used"] == "a cat wearing sunglasses"



def test_progress_lines_from_the_worker_are_shown_and_do_not_end_the_request(tmp_path, monkeypatch):
    """The worker reports steps before its answer; the request must wait for the answer."""
    import base64
    import threading

    import local_client

    gate = tmp_path / "go"
    worker = tmp_path / "steps.py"
    worker.write_text(
        "import json, os, sys, time, base64\n"
        "sys.stdin.readline()\n"
        "say = lambda m: (sys.stdout.write(json.dumps(m) + '\\n'), sys.stdout.flush())\n"
        "say({'stage': 'load', 'what': 'm'})\n"
        "say({'progress': 3, 'steps': 20})\n"
        f"while not os.path.exists({str(gate)!r}): time.sleep(0.05)\n"
        f"say({{'ok': True, 'image': {base64.b64encode(png(4, 2)).decode()!r}, 'prompt': 'a cat'}})\n"
    )
    monkeypatch.setattr(local_client, "WORKER", [str(worker)])
    monkeypatch.setattr(local_client, "LOG", str(tmp_path / "worker.log"))
    monkeypatch.setattr(local_client, "available", lambda: True)
    monkeypatch.setenv("AI_PROVIDER", "local")
    done = {}
    t = threading.Thread(target=lambda: done.setdefault("r", client.post("/api/generate", json={"prompt": "a cat"})))
    t.start()
    for _ in range(200):
        p = client.get("/api/progress").json()
        if p["stage"] == "steps":
            break
        __import__("time").sleep(0.05)
    assert p["busy"] and (p["step"], p["steps"]) == (3, 20)
    assert "r" not in done  # still waiting for the picture
    gate.write_text("")
    t.join(10)
    assert done["r"].status_code == 200 and done["r"].json()["image"]
    assert not client.get("/api/progress").json()["busy"]
    local_client._proc = None


def test_packages_added_by_an_update_are_installed_once_on_start(tmp_path, monkeypatch):
    """The desktop icon skips the .bat that installs packages; the app must catch up itself."""
    import launch

    (tmp_path / ".venv").mkdir()
    (tmp_path / "requirements.txt").write_text("pillow\nopencv-python-headless\n")
    (tmp_path / ".venv" / "installed.txt").write_text("pillow\n")
    calls = []
    monkeypatch.setattr(launch, "HERE", str(tmp_path))
    monkeypatch.setattr(launch, "LOG", str(tmp_path / "launch.log"))
    monkeypatch.setattr(launch.subprocess, "call", lambda cmd, **kw: calls.append(cmd) or 0)
    launch.update_packages()
    launch.update_packages()
    assert len(calls) == 1 and calls[0][-2:] == ["-r", str(tmp_path / "requirements.txt")]


def test_sharpening_runs_on_this_computer(local):
    files = {"image": ("i.png", png(8, 6), "image/png")}
    assert client.post("/api/sharpen", files=files).status_code == 200
    assert local.calls == [("sharpen", (8, 6))]


def test_a_request_is_matched_by_meaning_here_and_never_fails_the_page(local, monkeypatch):
    assert client.post("/api/meaning", data={"text": "spor salonundan çıkmış gibi"}).json()["match"]["say"] == "kaslı yap"
    assert client.post("/api/meaning", data={"text": "çök"}).json() == {"match": None}
    local.ready = False
    assert client.post("/api/meaning", data={"text": "x"}).json() == {"match": None}
    assert [c[0] for c in local.calls] == ["meaning", "meaning"]


def test_erasing_takes_the_painted_part_or_the_caption_where_asked(local):
    image = ("i.png", png(8, 6), "image/png")
    assert client.post("/api/erase", files={"image": image}, data={"where": "top"}).status_code == 200
    assert client.post("/api/erase", files={"image": image, "mask": ("m.png", png(8, 6), "image/png")}).status_code == 200
    assert client.post("/api/erase", files={"image": image}, data={"where": "middle"}).status_code == 422
    assert client.post("/api/erase", files={"image": image, "mask": ("m.png", png(4, 4), "image/png")}).status_code == 422
    assert local.calls == [("erase", (8, 6), False, "top"), ("erase", (8, 6), True, "all")]


def test_a_face_swap_runs_on_this_computer_and_says_plainly_when_there_is_no_face(local, monkeypatch):
    files = {"image": ("i.png", png(8, 6), "image/png"), "face": ("f.png", png(4, 4), "image/png")}
    assert client.post("/api/swap", files=files, data={"everyone": "true", "mode": "paste"}).status_code == 200
    assert local.calls == [("swap", (8, 6), (4, 4), True, "paste", None, None, False)]
    assert client.post("/api/swap", files=files, data={"mode": "melt"}).status_code == 422
    # Two people in one photo: the face is taken from the photo itself, by where it is.
    one = {"image": ("i.png", png(8, 6), "image/png")}
    assert client.post("/api/swap", files=one, data={"person": "right", "source_person": "left"}).status_code == 200
    assert local.calls[-1] == ("swap", (8, 6), None, False, "swap", "right", "left", False)
    assert client.post("/api/swap", files=one, data={"person": "behind"}).status_code == 422
    assert client.post("/api/swap", files=one).status_code == 422  # no face and none named
    # The user's own fit of a new head, quickly first: inside its limits only.
    fit = {"mode": "head", "adjust_x": "0.2", "adjust_scale": "1.3", "preview": "true"}
    assert client.post("/api/swap", files=files, data=fit).status_code == 200
    assert local.adjusted == ({"x": 0.2, "y": 0.0, "scale": 1.3, "angle": 0.0}, True)
    assert client.post("/api/swap", files=files, data={**fit, "adjust_scale": "5"}).status_code == 422
    local.calls.clear()
    r = client.post("/api/swap", files={"image": ("i.png", png(8, 6), "image/png"), "face": ("f.png", png(1, 1), "image/png")})
    assert r.status_code == 422 and r.json()["detail"] == "yüz fotoğrafında yüz bulamadım"


def test_an_expression_is_changed_on_this_computer_and_only_one_it_knows(local, monkeypatch):
    files = {"image": ("i.png", png(8, 6), "image/png")}
    r = client.post("/api/expression", files=files, data={"expression": "sleepy", "person": "right", "level": "less"})
    assert r.status_code == 200 and local.calls[-1] == ("expression", (8, 6), "sleepy", "right", "less")
    for bad in ({"expression": "evil"}, {"expression": "sleepy", "level": "max"}, {"expression": "sleepy", "person": "behind"}):
        assert client.post("/api/expression", files=files, data=bad).status_code == 422


def test_more_photos_of_the_person_and_their_hair_reach_the_swap_and_advice_comes_back(local):
    files = [("image", ("i.png", png(8, 6), "image/png")), ("face", ("f.png", png(4, 4), "image/png")),
             ("more_faces", ("m1.png", png(5, 5), "image/png")), ("more_faces", ("m2.png", png(6, 6), "image/png"))]
    r = client.post("/api/swap", files=files + [("hair_photo", ("h.png", png(7, 7), "image/png"))],
                    data={"hair": "short-curly:black"})
    assert r.status_code == 200 and r.json()["advice"] == ["Yüz fotoğrafı karanlık."]
    assert local.more == [(5, 5), (6, 6)] and local.hair == "short-curly:black" and local.hair_photo == (7, 7)
    assert client.post("/api/swap", files=files, data={"hair": "purple-mohawk"}).status_code == 422
    many = files[:2] + [("more_faces", (f"m{i}.png", png(5, 5), "image/png")) for i in range(5)]
    assert client.post("/api/swap", files=many).status_code == 422


def test_a_look_asked_for_reaches_the_swap_and_what_the_model_was_told_comes_back(local):
    files = [("image", ("i.png", png(8, 6), "image/png")), ("face", ("f.png", png(4, 4), "image/png"))]
    r = client.post("/api/swap", files=files, data={"edit_prompt": "  doğal   cilt dokusu "})
    assert r.status_code == 200 and local.edit_prompt == "doğal cilt dokusu"
    assert "doğal cilt dokusu" in r.json()["prompt_used"]
    r = client.post("/api/swap", files=files, data={"edit_prompt": "   "})  # only spaces: none
    assert r.status_code == 200 and local.edit_prompt == "" and "prompt_used" not in r.json()
    long = "x" * (backend.local_ai.EDIT_PROMPT_MAX + 1)
    assert client.post("/api/swap", files=files, data={"edit_prompt": long}).status_code == 422
    # Paste and the fit preview draw nothing: the words are not passed on.
    for extra in ({"mode": "paste"}, {"mode": "head", "preview": "true"}):
        r = client.post("/api/swap", files=files, data={"edit_prompt": "doğal ışık", **extra})
        assert r.status_code == 200 and local.edit_prompt == "" and "prompt_used" not in r.json()
    assert client.post("/api/swap", files=files, data={"keep_hair": "true"}).status_code == 200 and local.keep_hair
    assert client.post("/api/swap", files=files).status_code == 200 and not local.keep_hair  # not asked: the hair changes


def test_a_photo_is_measured_here_for_the_brain(monkeypatch):
    pytest.importorskip("cv2")
    import faces
    import faceswap

    if not faces.available():
        pytest.skip("no face finder models")
    kps = [[100 + x, 50 + y] for x, y in faceswap.TEMPLATE]
    monkeypatch.setattr(faces, "find", lambda img: [{"x": 100, "y": 50, "w": 112, "h": 112, "score": 0.9, "kps": kps}])
    r = client.post("/api/look", files={"image": ("i.png", png(320, 240), "image/png")})
    assert r.status_code == 200
    j = r.json()
    assert (j["width"], j["height"]) == (320, 240) and len(j["faces"]) == 1 and j["faces"][0]["place"] == ""


def test_how_alike_a_swapped_face_came_out_comes_back_with_it(local, monkeypatch):
    monkeypatch.setattr(local, "swap", lambda *a, **k: (png(8, 6), "", [], {"arcface": 70.2, "sface": 81.0}))
    files = [("image", ("i.png", png(8, 6), "image/png")), ("face", ("f.png", png(4, 4), "image/png"))]
    r = client.post("/api/swap", files=files)
    assert r.status_code == 200 and r.json()["checks"] == {"arcface": 70.2, "sface": 81.0}


def test_the_update_token_is_kept_and_never_sent_back(tmp_path, monkeypatch):
    import updater

    env = tmp_path / ".env"
    env.write_text("")
    backend.app.state.env_path = str(env)
    monkeypatch.setattr(updater, "_get", lambda url, **_: b'{"sha": "' + b"c" * 40 + b'", "commit": {"message": "x"}}')
    secret = "github_pat_" + "z" * 40
    try:
        r = client.post("/api/update/token", data={"token": secret}, headers={"origin": "https://evil.example"})
        assert r.status_code == 403 and secret not in env.read_text()
        r = client.post("/api/update/token", data={"token": secret})
        assert r.status_code == 200 and secret in env.read_text() and secret not in r.text
        assert secret not in client.get("/api/update").text
    finally:
        backend.app.state.env_path = None
        monkeypatch.delenv("UPDATE_TOKEN", raising=False)


def test_an_installed_update_restarts_the_app(monkeypatch):
    import threading

    import updater

    monkeypatch.setattr(updater, "install", lambda: {"installed": 3, "sha": "d" * 40, "message": "x"})
    restarted = threading.Event()
    backend.app.state.restart = restarted.set
    try:
        r = client.post("/api/update")
        assert r.status_code == 200 and r.json()["restarting"]
        assert restarted.wait(5)
    finally:
        backend.app.state.restart = None


def test_an_update_waits_for_a_running_training(monkeypatch):
    import updater

    installed = []
    monkeypatch.setattr(updater, "install", lambda: installed.append(1) or {"installed": 1, "sha": "d" * 40, "message": "x"})
    monkeypatch.setitem(backend.app.state.tuning, "running", True)
    r = client.post("/api/update")
    assert r.status_code == 409 and "eğitim" in r.json()["detail"] and not installed


def test_an_update_waits_for_a_picture_being_made(monkeypatch):
    # The update stops the worker: a picture half drawn would be lost without a word.
    import updater

    installed = []
    monkeypatch.setattr(updater, "install", lambda: installed.append(1) or {"installed": 1, "sha": "d" * 40, "message": "x"})
    monkeypatch.setattr(backend.app.state.local, "progress", lambda: {"busy": True})
    r = client.post("/api/update")
    assert r.status_code == 409 and "çiziliyor" in r.json()["detail"] and not installed


def test_the_speed_is_chosen_from_the_app_only(monkeypatch, tmp_path):
    monkeypatch.setattr(backend.local_ai, "STATE", str(tmp_path / "state.json"))
    assert client.get("/api/speed").json()["speed"] == "balanced"
    assert client.post("/api/speed", data={"speed": "fast"}).json()["speed"] == "fast"
    assert client.get("/api/speed").json()["speed"] == "fast"
    assert client.post("/api/speed", data={"speed": "turbo"}).status_code == 422
    other = client.post("/api/speed", data={"speed": "quality"}, headers={"Origin": "https://evil.example"})
    assert other.status_code == 403 and client.get("/api/speed").json()["speed"] == "fast"


def test_a_request_can_be_cancelled_and_the_next_starts_a_new_worker(tmp_path, monkeypatch):
    """Cancel ends the worker mid-picture: the request says so, the app stays up."""
    import threading
    import time

    import local_client

    worker = tmp_path / "slow.py"
    worker.write_text(
        "import json, sys, time\n"
        "sys.stdin.readline()\n"
        "sys.stdout.write(json.dumps({'progress': 1, 'steps': 20}) + '\\n'); sys.stdout.flush()\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(local_client, "WORKER", [str(worker)])
    monkeypatch.setattr(local_client, "LOG", str(tmp_path / "worker.log"))
    monkeypatch.setattr(local_client, "available", lambda: True)
    monkeypatch.setenv("AI_PROVIDER", "local")
    notes = []
    monkeypatch.setattr(local_client.local_ai, "_note", notes.append)
    assert client.post("/api/cancel").json() == {"cancelled": False}  # nothing running
    done = {}
    t = threading.Thread(target=lambda: done.setdefault("r", client.post("/api/generate", json={"prompt": "a cat"})))
    t.start()
    for _ in range(200):
        if client.get("/api/progress").json()["stage"] == "steps":
            break
        time.sleep(0.05)
    running, now = local_client._proc, client.get("/api/progress").json()["request_id"]
    # A late press for a request that has ended never stops this one.
    assert now and client.post("/api/cancel", data={"request_id": "0-0"}).json() == {"cancelled": False}
    assert running.poll() is None
    assert client.post("/api/cancel", data={"request_id": now}).json() == {"cancelled": True}
    t.join(10)
    assert done["r"].status_code == 409 and done["r"].json()["detail"] == backend.CANCELLED  # the page's ended.js matches it
    assert any("ended: cancelled by the user" in line for line in notes)  # apart from model errors in the log
    assert local_client._proc is None and not client.get("/api/progress").json()["busy"]


def test_an_answer_that_cannot_be_read_ends_the_worker(tmp_path, monkeypatch):
    # Kept, what it writes next would be taken for the next request's answer.
    import local_client

    worker = tmp_path / "broken.py"
    worker.write_text("import sys, time\nsys.stdin.readline()\nprint('not json', flush=True)\ntime.sleep(60)\n")
    monkeypatch.setattr(local_client, "WORKER", [str(worker)])
    monkeypatch.setattr(local_client, "LOG", str(tmp_path / "worker.log"))
    monkeypatch.setattr(local_client.local_ai, "_note", lambda line: None)
    with pytest.raises(RuntimeError, match="okunamadı"):
        local_client.generate("a cat", "auto")
    assert local_client._proc is None


@pytest.mark.skipif(sys.platform == "win32", reason="counts processes with os.kill(pid, 0)")
def test_what_the_worker_started_ends_with_it(tmp_path, monkeypatch):
    import local_client

    worker, pid = tmp_path / "parent.py", tmp_path / "pid"
    worker.write_text("import subprocess, sys, time\nsys.stdin.readline()\n"
                      "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], stdout=subprocess.DEVNULL)\n"
                      f"open({str(pid)!r}, 'w').write(str(c.pid))\nprint('{{\"ok\": true, \"image\": \"\"}}', flush=True)\ntime.sleep(60)\n")
    monkeypatch.setattr(local_client, "WORKER", [str(worker)])
    monkeypatch.setattr(local_client, "LOG", str(tmp_path / "worker.log"))
    local_client.generate("a cat", "auto")
    local_client.stop()
    child = int(pid.read_text())
    for _ in range(100):
        try:
            state = open(f"/proc/{child}/stat").read().split()[2] if os.path.isdir("/proc/self") else ""
            os.kill(child, 0)
        except OSError:
            return
        if state == "Z":
            return  # ended, only not collected yet
        time.sleep(0.05)
    pytest.fail("the process the worker started is still running")


def test_every_swap_setting_the_app_sends_is_one_the_worker_side_takes(monkeypatch):
    # The fake engine above takes whatever the app sends; the real one is checked here.
    import local_client

    asked = []
    monkeypatch.setattr(local_client, "_answer", lambda request: asked.append(request) or {"image": "", "ok": True})
    monkeypatch.setattr(local_client, "available", lambda: True)
    photo = ("a.png", png(64, 64), "image/png")
    r = client.post("/api/swap", files={"image": photo, "face": photo}, data={"mode": "head"})
    assert r.status_code == 200 and asked[0]["op"] == "swap" and asked[0]["mode"] == "head"


def test_a_silent_worker_is_stopped(tmp_path, monkeypatch):
    """A worker that hangs (no progress, no answer) is ended after the stall limit."""
    import local_client

    worker = tmp_path / "hang.py"
    worker.write_text("import sys, time\nsys.stdin.readline()\ntime.sleep(60)\n")
    monkeypatch.setattr(local_client, "WORKER", [str(worker)])
    monkeypatch.setattr(local_client, "LOG", str(tmp_path / "worker.log"))
    monkeypatch.setattr(local_client, "available", lambda: True)
    monkeypatch.setattr(local_client, "stall_seconds", lambda: 0.5)
    monkeypatch.setenv("AI_PROVIDER", "local")
    r = client.post("/api/generate", json={"prompt": "a cat"})
    assert r.status_code == 502 and "ilerlemiyordu" in r.json()["detail"]
    assert local_client._proc is None


def test_on_windows_the_app_opens_in_its_own_window_unless_a_browser_is_asked_for(monkeypatch):
    import launch

    monkeypatch.setattr(launch, "SYSTEM", "Windows")
    for setting, choice in (("", "window"), ("auto", "window"), ("window", "window"), ("edge", "auto"),
                            ("opera", "opera"), ("default", "default")):
        monkeypatch.setenv("APP_BROWSER", setting)
        assert launch.browser_choice() == choice, setting


def test_the_own_window_keeps_the_page_storage_and_falls_back_when_it_cannot_open(monkeypatch, tmp_path):
    import types

    import launch

    monkeypatch.setattr(launch, "LOG", str(tmp_path / "launch.log"))
    started = {}
    fake = types.SimpleNamespace(settings={}, create_window=lambda *a, **k: object(),
                                 start=lambda **k: started.update(k))
    monkeypatch.setattr(launch, "webview_module", lambda: fake)
    holder: dict = {}
    assert launch.own_window(holder) and "webview" in holder
    assert started["storage_path"] == launch.WEBVIEW_DATA and started["private_mode"] is False
    assert fake.settings["ALLOW_DOWNLOADS"]

    def no_webview2(**_):
        raise RuntimeError("WebView2 runtime missing")

    fake.start = no_webview2
    assert not launch.own_window({})  # then a browser opens instead
    monkeypatch.setattr(launch, "webview_module", lambda: None)
    assert not launch.own_window({})


def test_the_desktop_icon_under_the_old_name_takes_the_new_one(tmp_path, monkeypatch):
    import launch
    monkeypatch.setattr(launch, "SYSTEM", "Windows")
    (tmp_path / (launch.OLD_NAMES[0] + ".lnk")).write_bytes(b"link")
    launch.rename_old_shortcuts(str(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == [launch.NAME + ".lnk"]
    # With both there, the old one goes, so the desktop is left with one icon.
    (tmp_path / (launch.OLD_NAMES[0] + ".lnk")).write_bytes(b"old")
    launch.rename_old_shortcuts(str(tmp_path))
    assert (tmp_path / (launch.NAME + ".lnk")).read_bytes() == b"link"
    assert len(list(tmp_path.iterdir())) == 1


def test_a_new_icon_reaches_the_desktop_icon_file_only_when_there_is_one(tmp_path, monkeypatch):
    import launch
    monkeypatch.setattr(launch, "SYSTEM", "Linux")
    monkeypatch.setattr(launch, "HERE", str(tmp_path))
    launch.refresh_icon()
    assert not list(tmp_path.iterdir())  # no shortcut made yet: nothing is drawn
    old = tmp_path / ".app-icon.png"
    old.write_bytes(b"old picture")
    launch.refresh_icon()
    assert old.read_bytes() != b"old picture" and old.read_bytes().startswith(b"\x89PNG")


def test_on_windows_a_new_icon_is_drawn_under_a_new_name_and_the_shortcut_made_again(tmp_path, monkeypatch):
    import launch
    monkeypatch.setattr(launch, "SYSTEM", "Windows")
    monkeypatch.setattr(launch, "HERE", str(tmp_path))
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    monkeypatch.setattr(launch, "desktop_dir", lambda: str(desktop))
    made = []
    monkeypatch.setattr(launch, "install_shortcut", lambda: made.append(1))
    (desktop / (launch.NAME + ".lnk")).write_bytes(b"link")
    (tmp_path / ".app-icon.ico").write_bytes(b"old picture")
    launch.refresh_icon()
    assert made == [1]
    assert [p.name for p in tmp_path.glob(".app-icon*")] == [launch.WIN_ICON]
    launch.refresh_icon()  # once the new icon is there, nothing is made again
    assert made == [1]


def test_on_windows_the_worker_runs_without_expandable_segments(monkeypatch):
    import local_client

    # PyTorch's expandable segments failed inside its allocator on Windows (INTERNAL ASSERT).
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert "PYTORCH_CUDA_ALLOC_CONF" not in local_client.worker_env(windows=True)
    assert "expandable_segments" in local_client.worker_env(windows=False)["PYTORCH_CUDA_ALLOC_CONF"]
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128")  # the person's own setting stays
    assert local_client.worker_env(windows=True)["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"
    # Set in .env or Windows: taken out on Windows all the same, the rest kept.
    monkeypatch.setattr(local_client.local_ai, "_note", lambda line: None)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    assert "PYTORCH_CUDA_ALLOC_CONF" not in local_client.worker_env(windows=True)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128, expandable_segments:True")
    assert local_client.worker_env(windows=True)["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"


def test_a_cuda_failure_ends_the_worker_but_running_out_of_memory_does_not():
    import local_worker
    assert local_worker.gpu_broken(RuntimeError('!handles_.at(i) INTERNAL ASSERT FAILED at "CUDACachingAllocator.cpp":487'))
    assert not local_worker.gpu_broken(RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"))
    assert not local_worker.gpu_broken(ValueError("yüz bulunamadı"))


def test_a_reference_picture_is_taken_only_from_the_app_s_page_one_at_a_time(monkeypatch):
    import base64

    import meme_reference

    taken = []

    def fetch(url):
        taken.append(("fetch", url))
        if "bad" in url:
            raise meme_reference.FetchError("bu bilgisayardaki ya da yerel ağdaki adresler alınmaz")
        return b"\x89PNG small"

    monkeypatch.setattr(backend.app.state, "reference_fetch", fetch)
    monkeypatch.setattr(backend.app.state, "reference_youtube", lambda url: taken.append(("youtube", url)) or b"\x89PNG thumb")
    own = TestClient(backend.app, base_url="http://localhost:8787")
    page = {"origin": "http://localhost:8787"}
    r = own.post("/api/reference/fetch", json={"url": "https://cdn.example/a.png"}, headers=page)
    assert r.status_code == 200 and base64.b64decode(r.json()["image"]) == b"\x89PNG small"
    r = own.post("/api/reference/fetch", json={"url": "https://www.youtube.com/watch?v=abc"}, headers=page)
    assert base64.b64decode(r.json()["image"]) == b"\x89PNG thumb"
    r = own.post("/api/reference/fetch", json={"url": "https://bad.example/a.png"}, headers=page)
    assert r.status_code == 400 and "yerel ağ" in r.json()["detail"]
    # Another website open in the browser can't make this computer fetch for it.
    r = client.post("/api/reference/fetch", json={"url": "https://cdn.example/b.png"}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    # While one is being taken, a second is told to wait (not run beside it).
    backend.app.state.reference_lock.acquire()
    try:
        assert own.post("/api/reference/fetch", json={"url": "https://cdn.example/c.png"}, headers=page).status_code == 429
    finally:
        backend.app.state.reference_lock.release()
    assert taken == [("fetch", "https://cdn.example/a.png"), ("youtube", "https://www.youtube.com/watch?v=abc"),
                     ("fetch", "https://bad.example/a.png")]
