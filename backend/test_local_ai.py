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


def test_gtx16_cards_start_in_full_precision_with_the_small_model(card):
    card("NVIDIA GeForce GTX 1650", 4.0)
    assert local_ai.full_precision() and local_ai.gen_model() == "stabilityai/sd-turbo"
    card("NVIDIA GeForce RTX 4060 Laptop GPU", 8.0)
    assert not local_ai.full_precision() and local_ai.gen_model() == "stabilityai/sdxl-turbo"


def test_a_black_picture_is_retried_in_full_precision_and_remembered(card):
    card("NVIDIA GeForce RTX 3050", 4.0)
    results = iter([picture(0), picture(120)])
    out = local_ai._checked(lambda: next(results))
    assert not local_ai.is_black(out)
    assert local_ai.full_precision()  # kept for the next start
    assert local_ai.gen_model() == "stabilityai/sd-turbo"


def test_a_picture_black_also_in_full_precision_is_an_error(card):
    card("NVIDIA GeForce GTX 1650", 4.0)
    with pytest.raises(RuntimeError, match="siyah"):
        local_ai._checked(lambda: picture(0))


def test_dark_but_real_pictures_are_not_black():
    img = picture(0)
    img.putpixel((3, 3), (40, 30, 20))
    assert not local_ai.is_black(img)
