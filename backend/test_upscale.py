"""upscale.resize: when the network draws and when the picture is only resized. The network
is replaced by a stub, so no model is loaded."""

from PIL import Image

import upscale


def _count(monkeypatch):
    calls = []

    def fake(img, device):
        calls.append(img.size)
        return img.resize((img.width * 4, img.height * 4))

    monkeypatch.setattr(upscale, "enlarge4", fake)
    return calls


def test_the_network_draws_a_real_enlargement_unless_the_plain_setting_covers_it(monkeypatch):
    calls = _count(monkeypatch)
    img = Image.new("RGB", (100, 80), (120, 60, 30))
    monkeypatch.delenv(upscale.PLAIN_UP_TO, raising=False)

    assert upscale.resize(img, (120, 96), "cpu").size == (120, 96)  # below WORTH: plain
    assert calls == []
    assert upscale.resize(img, (200, 160), "cpu").size == (200, 160)  # 2x, setting off
    assert len(calls) == 1

    monkeypatch.setenv(upscale.PLAIN_UP_TO, "2")
    assert upscale.resize(img, (200, 160), "cpu").size == (200, 160)  # 2x: plain now
    assert len(calls) == 1
    assert upscale.resize(img, (201, 160), "cpu").size == (201, 160)  # just past 2x: network
    assert len(calls) == 2

    for raw in ("abc", "nan", ""):
        monkeypatch.setenv(upscale.PLAIN_UP_TO, raw)
        upscale.resize(img, (200, 160), "cpu")
    assert len(calls) == 5  # not a number: off
    monkeypatch.setenv(upscale.PLAIN_UP_TO, "9")
    upscale.resize(img, (400, 320), "cpu")
    upscale.resize(img, (401, 320), "cpu")
    assert len(calls) == 6  # held to 4
