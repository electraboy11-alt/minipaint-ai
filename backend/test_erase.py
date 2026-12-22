"""Erasing (erase.py): a meme caption is found where it is and not in a photo without one, and
only the erased part of the picture changes."""

import os

import pytest
from PIL import Image, ImageDraw, ImageFont

pytest.importorskip("cv2")
pytest.importorskip("numpy")

import erase  # noqa: E402

FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "meme-app", "fonts")


def photo(w=600, h=450):
    """A busy picture with no writing: a gradient, shapes, and a white box with a dark edge."""
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    for y in range(h):
        d.line([(0, y), (w, y)], fill=(40 + y // 3, 90, 160 - y // 4))
    d.ellipse((200, 120, 380, 330), fill=(220, 180, 150), outline=(30, 20, 20), width=3)
    d.rectangle((420, 300, 560, 420), fill=(245, 245, 245), outline=(10, 10, 10), width=2)
    return img


def captioned(img, top="", bottom=""):
    font = ImageFont.truetype(os.path.join(FONTS, next(f for f in os.listdir(FONTS) if f.lower().startswith("anton"))), 48)
    d = ImageDraw.Draw(img)
    if top:
        d.text((img.width // 2, 12), top, font=font, fill="white", stroke_width=3, stroke_fill="black", anchor="mt")
    if bottom:
        d.text((img.width // 2, img.height - 12), bottom, font=font, fill="white", stroke_width=3, stroke_fill="black", anchor="mb")
    return img


def test_a_caption_is_found_where_it_is_and_nothing_in_a_photo_without_one():
    assert erase.find_text(photo()) is None
    img = captioned(photo(), top="PAZARTESİ", bottom="BEN")
    top, bottom = erase.find_text(img, "top"), erase.find_text(img, "bottom")
    assert top.getbbox()[3] < img.height * erase.BAND < bottom.getbbox()[1]
    assert erase.find_text(captioned(photo(), bottom="BEN"), "top") is None


def test_only_the_erased_part_changes(monkeypatch):
    import numpy as np

    class Grey:
        def run(self, _names, feeds):
            return [np.full_like(feeds["image"], 128.0)]

    monkeypatch.setattr(erase, "_session", lambda: Grey())
    img = photo()
    mask = Image.new("L", img.size)
    ImageDraw.Draw(mask).rectangle((250, 150, 330, 230), fill=255)
    out = np.asarray(erase.erase(img, mask), np.int16)
    before = np.asarray(img, np.int16)
    assert abs(out[180:200, 280:300] - 128).max() <= 2  # filled
    far = np.ones(img.size[::-1], bool)
    far[140:240, 240:340] = False
    assert (out[far] == before[far]).all()  # untouched, pixel for pixel
    with pytest.raises(erase.EraseError):
        erase.erase(img, Image.new("L", img.size))


def test_the_erase_model_is_fetched_the_same_careful_way(tmp_path, monkeypatch):
    # A broken connection tried again; a file with the wrong checksum not kept, said plainly.
    import io

    import fetch

    monkeypatch.setattr(erase, "DIR", str(tmp_path))
    monkeypatch.setattr(erase, "MODEL", ("l.onnx", "0" * 64, 3, "https://example.invalid/"))
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    tries = []

    class Answer(io.BytesIO):
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        tries.append(1)
        if len(tries) == 1:
            raise TimeoutError("no answer")
        return Answer(b"bad")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    with pytest.raises(erase.EraseError, match="bozuk"):
        erase.download()
    assert len(tries) == 2 and list(tmp_path.iterdir()) == []
