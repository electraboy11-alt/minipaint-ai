"""The Python cage's backend half (cage.py): files only after their hashes check out, the
page's policy, and no API for a page without an origin."""

import base64
import hashlib
import io
import json
import tarfile

import pytest
from fastapi.testclient import TestClient

import app as backend
import cage

WHEEL = b"numpy wheel bytes"
PIL_WHEEL = b"pillow wheel bytes"


def core_tgz(lock):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in cage.CORE_FILES:
            data = json.dumps(lock).encode() if name == "pyodide-lock.json" else name.encode()
            info = tarfile.TarInfo("package/" + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    lock = {"packages": {"numpy": {"file_name": "numpy.whl", "sha256": hashlib.sha256(WHEEL).hexdigest()},
                         "pillow": {"file_name": "pillow.whl", "sha256": hashlib.sha256(PIL_WHEEL).hexdigest()}}}
    core = core_tgz(lock)
    monkeypatch.setattr(cage, "DIR", str(tmp_path / "pyodide"))
    monkeypatch.setattr(cage, "CORE_SHA512", base64.b64encode(hashlib.sha512(core).digest()).decode())
    served = {cage.CORE_URL: core, cage.PACKAGES_URL + "numpy.whl": WHEEL, cage.PACKAGES_URL + "pillow.whl": PIL_WHEEL}
    return served


def test_the_files_are_kept_only_when_every_hash_matches(downloads):
    assert not cage.ready()
    bad = dict(downloads)
    bad[cage.PACKAGES_URL + "numpy.whl"] = b"changed on the way"
    with pytest.raises(ValueError, match="doğrulanamadı"):
        cage.install(bad.__getitem__)
    assert not cage.ready()
    cage.install(downloads.__getitem__)
    assert cage.ready() and "numpy.whl" in cage.files()


def test_a_changed_core_is_refused(downloads):
    downloads[cage.CORE_URL] += b"x"
    with pytest.raises(ValueError):
        cage.install(downloads.__getitem__)
    assert not cage.ready()


def test_the_page_may_fetch_only_the_pyodide_files():
    policy = cage.csp("localhost:8787")
    assert "connect-src http://localhost:8787/cage/pyodide/;" in policy and "default-src 'none'" in policy
    assert "'unsafe-eval'" not in policy and "/api" not in policy


def test_a_page_without_an_origin_gets_no_api_and_only_the_listed_files(downloads):
    cage.install(downloads.__getitem__)
    own = TestClient(backend.app, base_url="http://localhost:8787")
    null = {"origin": "null"}
    for path in ("/api/tools", "/api/brain", "/api/update", "/meme.html", "/cage/cage.html"):
        assert own.get(path, headers=null).status_code == 403
    assert own.post("/api/cage/setup", headers=null).status_code == 403
    assert own.post("/api/cage/setup", headers={"origin": "https://evil.example"}).status_code == 403
    r = own.get("/cage/pyodide/numpy.whl", headers=null)
    assert r.status_code == 200 and r.content == WHEEL and r.headers["access-control-allow-origin"] == "*"
    for name in (".env", "..%2f..%2f.env", "pyodide.whl", "cage.py"):
        assert own.get("/cage/pyodide/" + name, headers=null).status_code == 404
    page = own.get("/cage/cage.html")
    assert page.status_code == 200 and page.headers["content-security-policy"] == cage.csp("localhost:8787")
