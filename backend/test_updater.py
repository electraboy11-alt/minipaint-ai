import io
import os
import zipfile

import pytest

import updater


def archive(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr("owner-repo-abc123/" + name, data)
    return buf.getvalue()


def test_an_update_writes_the_app_and_leaves_this_computer_s_files(tmp_path):
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / ".env").write_text("UPDATE_TOKEN=mine\n")
    (tmp_path / "backend" / "app.py").write_text("old")
    data = archive({
        "backend/app.py": "new", "meme.html": "page", "backend/.env": "theirs", "backend/launch.log": "x",
        ".venv/lib/x.py": "x", "backend/.app-profile/Default/Prefs": "x",
    })
    assert updater.install_zip(data, str(tmp_path)) == 2
    assert (tmp_path / "backend" / "app.py").read_text() == "new"
    assert (tmp_path / "meme.html").read_text() == "page"
    assert (tmp_path / "backend" / ".env").read_text() == "UPDATE_TOKEN=mine\n"
    assert not (tmp_path / "backend" / "launch.log").exists() and not (tmp_path / ".venv").exists()
    assert not (tmp_path / "backend" / ".app-profile").exists()


def test_an_archive_with_a_path_outside_the_folder_writes_nothing(tmp_path):
    data = archive({"backend/app.py": "new", "../evil.py": "x"})
    with pytest.raises(updater.UpdateError):
        updater.install_zip(data, str(tmp_path / "app"))
    assert not (tmp_path / "evil.py").exists() and not (tmp_path / "app").exists()


def test_an_archive_of_something_else_is_refused(tmp_path):
    with pytest.raises(updater.UpdateError):
        updater.install_zip(archive({"README.md": "x"}), str(tmp_path))


def test_without_a_token_a_private_repository_asks_for_one(monkeypatch):
    monkeypatch.delenv("UPDATE_TOKEN", raising=False)

    def refused(url, **_):
        raise updater.UpdateError("GitHub erişimi reddetti: güncelleme anahtarı eksik (HTTP 404)")

    monkeypatch.setattr(updater, "_get", refused)
    s = updater.status(fresh=True)
    assert s["needs_token"] and not s["available"]


def test_a_newer_commit_is_offered(monkeypatch, tmp_path):
    monkeypatch.setattr(updater, "STATE", str(tmp_path / "state.json"))
    monkeypatch.setattr(updater, "VERSION", str(tmp_path / "VERSION"))
    (tmp_path / "VERSION").write_text("a" * 40 + "\n")
    monkeypatch.setattr(updater, "_get", lambda url, **_: b'{"sha": "' + b"b" * 40 + b'", "commit": {"message": "x"}}')
    assert updater.status(fresh=True)["available"]
    monkeypatch.setattr(updater, "_get", lambda url, **_: b'{"sha": "' + b"a" * 40 + b'", "commit": {"message": "x"}}')
    assert not updater.status(fresh=True)["available"]


def test_saving_a_token_replaces_the_old_one_and_keeps_the_rest(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("AI_PROVIDER=local\nUPDATE_TOKEN=github_pat_" + "a" * 30 + "\n")
    monkeypatch.delenv("UPDATE_TOKEN", raising=False)
    updater.save_token("github_pat_" + "b" * 30, str(env))
    text = env.read_text()
    assert "AI_PROVIDER=local" in text and text.count("UPDATE_TOKEN=") == 1 and "b" * 30 in text
    with pytest.raises(updater.UpdateError):
        updater.save_token("not a token", str(env))
    monkeypatch.delenv("UPDATE_TOKEN", raising=False)


def test_a_key_that_cannot_see_the_repository_is_fixed_on_github_not_replaced(monkeypatch):
    monkeypatch.setenv("UPDATE_TOKEN", "github_pat_" + "a" * 30)

    def refused(code):
        def get(url, **_):
            raise updater.UpdateError(updater._refusal(code, False))
        return get

    monkeypatch.setattr(updater, "_get", refused(404))
    s = updater.status(fresh=True)
    assert s["fix_on_github"] and not s["needs_token"] and "minipaint-ai" in s["error"]
    monkeypatch.setattr(updater, "_get", refused(401))
    s = updater.status(fresh=True)
    assert not s["fix_on_github"] and "yeni bir anahtar" in s["error"]


def test_a_token_is_saved_into_an_env_file_written_in_the_windows_code_page(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_bytes("# açıklama\r\nAI_PROVIDER=local\r\n".encode("cp1254"))
    updater.save_token("github_pat_" + "c" * 30, str(env))
    text = env.read_text(encoding="utf-8")
    assert "AI_PROVIDER=local" in text and "UPDATE_TOKEN=github_pat_" in text
    monkeypatch.delenv("UPDATE_TOKEN", raising=False)


def test_a_key_that_is_refused_is_dropped_for_a_public_repository(monkeypatch):
    import urllib.error
    import urllib.request

    monkeypatch.setenv("UPDATE_TOKEN", "github_pat_" + "a" * 30)
    sent = []

    class Answer(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def urlopen(req, timeout):
        keyed = req.get_header("Authorization") is not None
        sent.append(keyed)
        if keyed:
            raise urllib.error.HTTPError(req.full_url, 401, "bad", {}, None)
        return Answer(b"ok")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    assert updater._get("https://api.github.com/x") == b"ok"
    assert sent == [True, False]
