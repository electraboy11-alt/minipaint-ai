"""The fixed looks and building blocks (effects.py), recipes (recipes.py) and their endpoints."""

import base64
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import app as backend
import effects
import recipes


def photo(w=300, h=200):
    """A small test picture with detail: a gradient sky, a face left of the middle, ground."""
    x = np.linspace(0, 1, w)[None, :, None]
    y = np.linspace(0, 1, h)[:, None, None]
    img = Image.fromarray((np.concatenate([60 + 120 * x + 0 * y, 120 + 60 * y + 0 * x, 220 - 80 * x * y], axis=2)).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.ellipse((w // 5, h // 5, w // 2, 4 * h // 5), fill=(220, 180, 150))
    d.line((0, h // 3, w, h // 2), fill=(20, 20, 20), width=3)
    d.rectangle((0, 3 * h // 4, w, h), fill=(40, 60, 30))
    return img


def far(a, b):
    return float(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).mean())


@pytest.mark.parametrize("name", sorted(effects.LOOKS))
def test_each_look_changes_the_picture_keeps_its_size_and_repeats_the_same(name):
    img = photo()
    out = effects.look(img, name, 6)
    assert out.size == img.size and out.mode == "RGB"
    assert far(out, img) > 2
    assert far(out, effects.look(img, name, 6)) == 0


@pytest.mark.parametrize("name", ["deep_fried", "old_photo", "vhs", "pixel_art"])
def test_a_stronger_look_goes_further_from_the_photo(name):
    img = photo()
    assert far(effects.look(img, name, 9), img) > far(effects.look(img, name, 2), img)


def test_a_mirror_is_the_photo_flipped():
    img = photo()
    assert far(effects.look(img, "mirror").transpose(Image.FLIP_LEFT_RIGHT), img) == 0


def test_two_pictures_side_by_side_or_stacked_keep_both_and_their_labels_show():
    a, b = photo(300, 200), photo(150, 300)
    side = effects.combine(a, b)
    assert side.height == 200 and side.width > 300 + 100  # b made as high as a, beside it
    stacked = effects.combine(a, b, stacked=True)
    assert stacked.width == 150 and stacked.height > 100 + 300
    labelled = effects.combine(a, b, labels=["önce", "sonra"])
    top = (0, 0, 300, 50)
    assert far(labelled.crop(top), side.crop(top)) > 5  # the label is written at the top
    bottom = (0, 150, 300, 200)
    assert far(labelled.crop(bottom), side.crop(bottom)) == 0  # and only there


def test_an_instagram_shape_keeps_the_whole_photo_in_the_middle():
    img = photo(300, 200)
    story = effects.reshape(img, "9:16")
    assert abs(story.width / story.height - 9 / 16) < 0.01
    left, top = (story.width - 300) // 2, (story.height - 200) // 2
    assert far(story.crop((left, top, left + 300, top + 200)), img) == 0  # nothing cut off
    assert story.getpixel((story.width // 2, 2)) != (255, 255, 255)  # filled, not left white


def test_a_border_frames_the_photo_and_a_bigger_one_is_wider():
    img = photo()
    thin, thick = effects.border(img, 1, "black"), effects.border(img, 8, "black")
    assert thick.width > thin.width > img.width
    assert thick.getpixel((0, 0)) == (0, 0, 0)


def test_capitals_follow_turkish_rules():
    assert effects.tr_upper("iğdır ışık") == "İĞDIR IŞIK"


@pytest.fixture
def env(tmp_path):
    # Set and put back by hand: monkeypatch deletes an app.state value on undo.
    path = tmp_path / ".env"
    path.write_text("", encoding="utf-8")
    before = backend.app.state.env_path
    backend.app.state.env_path = str(path)
    yield str(path)
    backend.app.state.env_path = before


def png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_the_effect_endpoint_works_without_any_ai_and_says_what_is_wrong(env, monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "openai")
    client = TestClient(backend.app)
    r = client.post("/api/effect", files={"image": ("i.png", png(photo()))}, data={"effect": "vhs", "strength": "7"})
    assert r.status_code == 200
    out = Image.open(io.BytesIO(base64.b64decode(r.json()["image"])))
    assert out.size == (300, 200)
    r = client.post("/api/effect", files={"image": ("i.png", png(photo())), "other": ("o.png", png(photo(100, 100)))},
                    data={"effect": "side_by_side", "other_first": "true", "labels": json.dumps(["ÖNCE", "SONRA"])})
    assert r.status_code == 200
    both = Image.open(io.BytesIO(base64.b64decode(r.json()["image"])))
    assert both.height == 100 and both.width > 150 + 100  # the photo made as high as the other, beside it
    for data, files in [({"effect": "rainbow"}, {}), ({"effect": "stack"}, {}), ({"effect": "vhs", "strength": "11"}, {}),
                        ({"effect": "ratio", "ratio": "3:7"}, {})]:
        r = client.post("/api/effect", files={"image": ("i.png", png(photo())), **files}, data=data)
        assert r.status_code == 422, data


def test_recipes_are_checked_kept_and_deleted_and_the_apps_own_stay(env):
    names = [r["name"] for r in recipes.all_recipes(env)]
    assert "Önce / Sonra" in names
    steps = [{"tool": "effect", "look": "noir"}, {"tool": "caption", "top": "PAZARTESİ"}]
    saved = recipes.save(env, "Pazartesi modu", steps, ["pazartesi"])
    assert saved["own"] and saved["steps"] == steps and "pazartesi" in saved["aliases"]
    assert [r["id"] for r in recipes.all_recipes(env) if r["own"]] == [saved["id"]]
    # Only the tools' own steps: nothing unknown, no questions, no code.
    for bad in ([{"tool": "python", "code": "import os"}], [{"tool": "ask_user", "question": "?"}],
                [{"tool": "effect", "look": "rainbow"}], []):
        with pytest.raises(ValueError):
            recipes.save(env, "Kötü", bad)
    with pytest.raises(ValueError):
        recipes.save(env, "Önce / Sonra", steps)  # the app's own name
    assert not recipes.delete(env, "once-sonra")
    assert recipes.delete(env, saved["id"]) and not [r for r in recipes.all_recipes(env) if r["own"]]


def test_a_recipe_of_the_same_name_is_not_replaced_unasked(env):
    """Before, saving a recipe under a name kept already silently replaced it."""
    import store

    first = recipes.save(env, "Pazartesi modu", [{"tool": "effect", "look": "noir"}, {"tool": "caption", "top": "A"}])
    other = [{"tool": "effect", "look": "vhs"}, {"tool": "caption", "top": "B"}]
    with pytest.raises(store.Exists):
        recipes.save(env, "pazartesi  MODU", other)
    assert [r["steps"] for r in recipes.all_recipes(env) if r["own"]] == [first["steps"]]
    both = recipes.save(env, "Pazartesi modu", other, mode="new")
    assert both["name"] == "Pazartesi modu-2" and len([r for r in recipes.all_recipes(env) if r["own"]]) == 2
    updated = recipes.save(env, "Pazartesi modu", other, mode="update")
    assert updated["id"] == first["id"] and updated["version"] == 2 and updated["steps"] == other
    assert {r["id"]: r["owner"] for r in recipes.all_recipes(env)}["once-sonra"] == "project"


def test_the_apps_own_recipes_are_valid_steps(env):
    for recipe in recipes.BUILTIN:
        assert recipes.checked_steps(recipe["steps"]) == recipe["steps"]


def test_recipe_endpoints_only_change_from_the_apps_own_page(env):
    own = TestClient(backend.app, base_url="http://localhost:8787")
    body = {"name": "Gazete", "steps": [{"tool": "effect", "look": "newspaper"}]}
    assert own.post("/api/recipes", json=body, headers={"origin": "https://evil.example"}).status_code == 403
    r = own.post("/api/recipes", json=body)
    assert r.status_code == 200
    rid = r.json()["recipe"]["id"]
    assert rid in [x["id"] for x in own.get("/api/recipes").json()["recipes"]]
    assert own.delete(f"/api/recipes/{rid}", headers={"origin": "https://evil.example"}).status_code == 403
    assert own.delete(f"/api/recipes/{rid}").status_code == 200
    assert own.post("/api/recipes", json={"name": "X", "steps": [{"tool": "nope"}]}).status_code == 422


def test_labels_take_turkish_capitals_and_english_ones_stay_english():
    assert effects.tr_upper("bir dakika") == "BİR DAKİKA"
    assert effects.tr_upper("this is fine") == "THIS IS FINE"
    assert effects.tr_upper("expectation vs reality") == "EXPECTATION VS REALITY"
    assert effects.tr_upper("monster şart") == "MONSTER ŞART"
