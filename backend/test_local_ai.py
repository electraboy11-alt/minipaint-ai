"""local_ai's choices that need no model or graphics card: precision, model, black pictures."""

import pytest
from PIL import Image

import local_ai


@pytest.fixture
def card(monkeypatch, tmp_path):
    """A pretend CUDA card; returns a setter for its name and memory."""
    monkeypatch.setattr(local_ai, "STATE", str(tmp_path / "state.json"))
    monkeypatch.setattr(local_ai, "HERE", str(tmp_path))
    monkeypatch.setattr(local_ai, "device", lambda: "cuda")
    monkeypatch.delenv("LOCAL_GEN_MODEL", raising=False)
    monkeypatch.setattr(local_ai, "unload", lambda: None)

    def use(name: str, gb: float) -> None:
        monkeypatch.setattr(local_ai, "gpu", lambda: (name, gb))

    return use


def picture(value: int) -> Image.Image:
    return Image.new("RGB", (8, 8), (value, value, value))


def test_small_cards_use_the_small_model_in_half_precision(card):
    card("NVIDIA GeForce GTX 1650", 4.0)
    assert not local_ai.full_precision() and local_ai.gen_model() == "stabilityai/sd-turbo"
    assert local_ai.needs_cudnn_benchmark("NVIDIA GeForce GTX 1650")
    card("NVIDIA GeForce RTX 4060 Laptop GPU", 8.0)
    assert not local_ai.full_precision() and local_ai.gen_model() == "stabilityai/sdxl-turbo"
    assert not local_ai.needs_cudnn_benchmark("NVIDIA GeForce RTX 4060 Laptop GPU")


def test_a_black_picture_is_retried_in_full_precision_and_remembered(card):
    card("NVIDIA GeForce RTX 3050", 8.0)
    assert local_ai.gen_model() == "stabilityai/sdxl-turbo"
    results = iter([picture(0), picture(120)])
    out = local_ai._checked(lambda: next(results))
    assert not local_ai.is_black(out)
    assert local_ai.full_precision()  # kept for the next start
    assert local_ai.gen_model() == "stabilityai/sd-turbo"


def test_a_picture_black_also_in_full_precision_is_an_error(card):
    card("NVIDIA GeForce GTX 1650", 4.0)
    local_ai.remember_full_precision("test")
    with pytest.raises(RuntimeError, match="siyah"):
        local_ai._checked(lambda: picture(0))


def test_dark_but_real_pictures_are_not_black():
    img = picture(0)
    img.putpixel((3, 3), (40, 30, 20))
    assert not local_ai.is_black(img)


def test_only_one_model_is_kept_in_memory(card, monkeypatch):
    card("NVIDIA GeForce GTX 1650", 4.0)
    loaded = []

    class Loader:
        @staticmethod
        def from_pretrained(model, **kw):
            class Pipe:
                def set_progress_bar_config(self, **_):
                    pass

            loaded.append(model)
            return Pipe()

    monkeypatch.setattr(local_ai, "_place", lambda *a: None)
    monkeypatch.setattr(local_ai, "unload", local_ai._pipes.clear)
    from types import SimpleNamespace

    fake_torch = SimpleNamespace(float32="f32", float16="f16", backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=False)))
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    local_ai._pipes.clear()
    local_ai._load("text2img", "gen", Loader)
    local_ai._load("instruct", "edit", Loader)
    assert list(local_ai._pipes) == ["instruct:edit"] and loaded == ["gen", "edit"]
    assert fake_torch.backends.cudnn.benchmark  # the GTX 16 fp16 fix
    local_ai._pipes.clear()


def test_total_ram_is_read():
    assert local_ai.total_ram_gb() > 0


def test_turkish_prompts_are_recognised_and_english_ones_left_alone():
    assert local_ai.looks_turkish("güneş gözlüklü bir kedi")
    assert local_ai.looks_turkish("kedi ve kopek")  # no Turkish letters
    assert not local_ai.looks_turkish("a cat wearing sunglasses")
    assert local_ai.english("a cat wearing sunglasses") == "a cat wearing sunglasses"


def test_without_the_translator_the_prompt_goes_as_written(monkeypatch, tmp_path):
    monkeypatch.setattr(local_ai, "HERE", str(tmp_path))

    def missing():
        raise RuntimeError("not downloaded")

    monkeypatch.setattr(local_ai, "_load_translator", missing)
    assert local_ai.english("güneş gözlüklü bir kedi") == "güneş gözlüklü bir kedi"
