import os

import pytest

import disk

huggingface_hub = pytest.importorskip("huggingface_hub")


def put(cache, repo, commit, files, ref="main"):
    """A model in a Hugging Face cache laid out as on disk: blobs, snapshot links, a ref."""
    base = cache / ("models--" + repo.replace("/", "--"))
    for name, size in files.items():
        blob = base / "blobs" / f"{commit}-{name.replace('/', '_')}"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(b"x" * size)
        link = base / "snapshots" / commit / name
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(blob, link)
    if ref:
        (base / "refs").mkdir(exist_ok=True)
        (base / "refs" / ref).write_text(commit)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    root = tmp_path / "hub"
    root.mkdir()
    monkeypatch.setattr(disk, "_scan", lambda: huggingface_hub.scan_cache_dir(root))
    monkeypatch.setattr(disk, "has_nvidia_card", lambda: True)
    monkeypatch.setattr(disk, "card_memory_gb", lambda: 4.0)
    monkeypatch.setattr(disk, "pip_cache", lambda: "")
    monkeypatch.setattr(disk, "xet_cache", lambda: "")
    monkeypatch.setattr(disk, "HERE", str(tmp_path))
    monkeypatch.setattr(disk, "ROOT", str(tmp_path))
    monkeypatch.delenv("LOCAL_GEN_MODEL", raising=False)
    return root


def test_cleaning_frees_copies_and_old_versions_and_keeps_what_the_app_loads(cache):
    put(cache, "stabilityai/sd-turbo", "a" * 40, {"unet/diffusion_pytorch_model.safetensors": 4000,
                                                    "unet/diffusion_pytorch_model.fp16.safetensors": 2000,
                                                    "model_index.json": 10})
    put(cache, "stabilityai/sd-turbo", "b" * 40, {"unet/old.safetensors": 3000}, ref=None)  # an older download
    before = {i["key"]: i["bytes"] for i in disk.report()["items"]}
    assert before["copies"] > 0 and before["revisions"] > 0
    out = disk.clean()
    assert out["freed"] >= before["copies"] + before["revisions"]
    snap = cache / "models--stabilityai--sd-turbo" / "snapshots"
    assert (snap / ("a" * 40) / "unet" / "diffusion_pytorch_model.fp16.safetensors").exists()
    assert not (snap / ("a" * 40) / "unet" / "diffusion_pytorch_model.safetensors").exists()
    assert not (snap / ("b" * 40)).exists()
    after = {i["key"]: i["bytes"] for i in out["items"]}
    assert after["copies"] == 0 and after["revisions"] == 0


def test_without_an_nvidia_card_the_full_size_files_stay(cache, monkeypatch):
    # On the processor the app loads the full-size files, not the fp16 ones.
    monkeypatch.setattr(disk, "has_nvidia_card", lambda: False)
    put(cache, "stabilityai/sd-turbo", "a" * 40, {"unet/m.safetensors": 4000, "unet/m.fp16.safetensors": 2000})
    disk.clean()
    assert (cache / "models--stabilityai--sd-turbo" / "snapshots" / ("a" * 40) / "unet" / "m.safetensors").exists()


def test_only_a_model_the_app_does_not_use_can_be_deleted(cache):
    put(cache, "stabilityai/sd-turbo", "a" * 40, {"model_index.json": 10})
    put(cache, "someone/other-model", "c" * 40, {"model.safetensors": 5000})
    models = {m["id"]: m["used"] for m in disk.report()["models"]}
    assert models == {"stabilityai/sd-turbo": True, "someone/other-model": False}
    with pytest.raises(ValueError):
        disk.delete_model("stabilityai/sd-turbo")
    assert disk.delete_model("someone/other-model") >= 5000
    assert not (cache / "models--someone--other-model").exists()


def test_the_app_leftovers_go_but_the_current_icon_stays(cache, tmp_path):
    (tmp_path / "x.update-tmp").write_bytes(b"half")
    (tmp_path / "launch.1.log").write_bytes(b"old log")
    (tmp_path / ".app-icon.ico").write_bytes(b"old")
    (tmp_path / ".app-icon-2.ico").write_bytes(b"new")
    disk.clean()
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == [".app-icon-2.ico"]


def test_the_models_status_tells_ready_missing_half_downloaded_and_wrong_size(cache, tmp_path, monkeypatch):
    here = tmp_path / "models"
    here.mkdir()
    (here / "ok.onnx").write_bytes(b"x" * 10)
    (here / "half.onnx.part").write_bytes(b"x" * 25)
    (here / "short.onnx").write_bytes(b"x" * 3)
    monkeypatch.setattr(disk, "model_files", lambda: [
        ("ok", "Hazır olan", str(here / "ok.onnx"), 10, False),
        ("half", "Yarım kalan", str(here / "half.onnx"), 100, False),
        ("short", "Eksik inen", str(here / "short.onnx"), 10, False),
        ("gone", "Hiç inmemiş", str(here / "gone.onnx"), 10, False),
        ("shipped", "Uygulamayla gelen", str(here / "shipped.onnx"), None, True),
    ])
    import local_ai

    put(cache, local_ai.POSE_MODEL, "c1", {"model.safetensors": 40})
    state = disk.models_status()
    files = {f["key"]: f for f in state["files"]}
    assert files["ok"]["state"] == "ready" and files["ok"]["bytes"] == 10
    assert files["half"]["state"] == "partial" and 0 < files["half"]["percent"] < 100
    assert files["short"]["state"] == "wrong_size"
    assert files["gone"]["state"] == "missing" and files["gone"]["bytes"] is None
    assert files["shipped"]["state"] == "missing" and files["shipped"]["bundled"]
    hf = {m["id"]: m for m in state["hf"]}
    assert hf[local_ai.POSE_MODEL]["present"] and hf[local_ai.POSE_MODEL]["bytes"] >= 40
    assert not hf[local_ai.CONTROLNET_MODEL]["present"]
    # No fill-in model here: only the best one is asked for, one is enough.
    fills = [m for m in hf if m in local_ai.inpaint_models()]
    assert fills == [local_ai.inpaint_models()[0]]
    # Never more than names, sizes and states: no path leaves the computer's own folders.
    assert all("/" not in f["file"] for f in state["files"])


def test_the_real_model_list_names_every_file_the_app_fetches():
    import erase
    import faceswap

    paths = {p for _, _, p, _, _ in disk.model_files()}
    assert erase.path() in paths
    assert {faceswap.path(k) for k in {**faceswap.MODELS, **faceswap.EXTRA}} <= paths
