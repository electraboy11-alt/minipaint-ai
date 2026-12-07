"""The brain's tools (drawops.py): only the fixed ops, every value checked, drawn where the
anchor says; and the endpoints that keep and run them."""

import base64
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as backend
import drawops

FACE = {"x": 100, "y": 200, "w": 100, "h": 120}
BALLOON = {"name": "Konuşma balonu", "params": [{"name": "text", "default": "Selam"}], "ops": [
    {"op": "shape", "kind": "ellipse", "anchor": "face", "box": [1.1, -0.9, 2.6, 0.1], "fill": "white", "outline": "black"},
    {"op": "text", "anchor": "face", "box": [1.2, -0.8, 2.5, 0], "text": "{text}", "colour": "black", "outline": "transparent"}]}


def photo():
    return Image.new("RGB", (600, 500), (40, 90, 160))


def changed(a, b):
    return np.abs(np.asarray(a, dtype=int) - np.asarray(b, dtype=int)).sum(axis=2) > 0


def test_a_face_anchored_shape_lands_beside_the_face_and_the_rest_stays():
    before = photo()
    out = drawops.run(before, BALLOON, {"text": "Naber"}, FACE)
    moved = changed(before, out)
    ys, xs = np.nonzero(moved)
    # Inside the balloon's box (to the face's right and above it), nothing elsewhere.
    assert xs.min() >= FACE["x"] + FACE["w"] - 2 and ys.max() <= FACE["y"] + FACE["h"] * 0.1 + 2
    assert not moved[400:, :].any()


def test_the_params_change_the_words():
    a = drawops.run(photo(), BALLOON, {"text": "Naber"}, FACE)
    b = drawops.run(photo(), BALLOON, {"text": "Hoşça kal dostum"}, FACE)
    assert changed(a, b).any()
    assert not changed(drawops.run(photo(), BALLOON, {}, FACE), drawops.run(photo(), BALLOON, {"text": "Selam"}, FACE)).any()


def test_a_face_tool_without_a_face_says_so():
    with pytest.raises(drawops.ToolError, match="yüz"):
        drawops.run(photo(), BALLOON, {}, None)


@pytest.mark.parametrize("tool, says", [
    ({"name": "kod", "ops": [{"op": "exec", "code": "import os"}]}, "op must be one of"),
    ({"name": "x y", "ops": []}, "ops must be"),
    ({"name": "x y", "ops": [{"op": "text", "text": "{__class__}", "box": [0, 0, 1, 1]}]}, "is not one of the tool's params"),
    ({"name": "x y", "ops": [{"op": "shape", "kind": "ellipse", "box": [0, 0, 1, 1], "fill": "url(file:///etc)"}]}, "colour"),
    ({"name": "x y", "ops": [{"op": "effect", "look": "../../app"}]}, "look must be"),
    ({"name": "x y", "ops": [{"op": "text", "text": "a", "box": [0, 0, 1, 1], "font": "/etc/passwd"}]}, "font must be"),
    ({"name": "x y", "ops": [{"op": "line", "points": [[0, 0]] * 500}]}, "points"),
    ({"name": "x y", "params": [{"name": "Kötü İsim"}], "ops": [{"op": "flip"}]}, "param"),
    ({"name": "x y", "ops": [{"op": "noise"}] * (drawops.MAX_OPS + 1)}, "ops must be"),
])
def test_anything_outside_the_language_is_refused_with_what_is_wrong(tool, says):
    with pytest.raises(drawops.ToolError, match=says):
        drawops.checked(tool)


def test_huge_numbers_are_held_to_their_limits():
    tool = drawops.checked({"name": "x y", "ops": [{"op": "blur", "radius": 1e9}, {"op": "pad", "size": 99},
                                                   {"op": "shape", "kind": "rect", "box": [-1e9, -1e9, 1e9, 1e9], "fill": "red"}]})
    out = drawops.run(photo(), tool)
    assert max(out.size) < 600 * 2  # the padding was held to its limit


def test_tools_are_kept_replaced_and_a_broken_entry_is_never_run(tmp_path):
    env = str(tmp_path / ".env")
    drawops.save(env, BALLOON)
    drawops.save(env, {**BALLOON, "description": "yeni"})
    kept = json.loads((tmp_path / "tools.json").read_text(encoding="utf-8"))
    kept.append({"id": "kotu", "name": "Kötü", "ops": [{"op": "exec"}]})
    (tmp_path / "tools.json").write_text(json.dumps(kept), encoding="utf-8")
    tools = drawops.all_tools(env)
    assert [t["name"] for t in tools] == ["Konuşma balonu"] and tools[0]["description"] == "yeni"
    assert drawops.find(env, "konuşma balonu")["id"] == drawops.find(env, "konusma-balonu")["id"]
    assert drawops.delete(env, "konusma-balonu") and not drawops.all_tools(env)


def test_the_page_keeps_tools_from_its_own_origin_and_runs_them(tmp_path):
    before = dict(backend.app.state._state)
    backend.app.state.env_path = str(tmp_path / ".env")
    try:
        own = TestClient(backend.app, base_url="http://localhost:8787")
        frame = {"name": "Kırmızı çerçeve", "ops": [{"op": "pad", "size": 0.05, "colour": "red"}]}
        assert own.post("/api/tools", json=frame, headers={"origin": "https://evil.example"}).status_code == 403
        assert own.post("/api/tools", json={"name": "x y", "ops": [{"op": "exec"}]}).status_code == 422
        assert own.post("/api/tools", json=frame).status_code == 200
        assert [t["name"] for t in own.get("/api/tools").json()["tools"]] == ["Kırmızı çerçeve"]
        buf = io.BytesIO()
        photo().save(buf, "PNG")
        r = own.post("/api/tool", files={"image": ("i.png", buf.getvalue(), "image/png")}, data={"name": "Kırmızı çerçeve"})
        out = Image.open(io.BytesIO(base64.b64decode(r.json()["image"])))
        assert out.width > 600 and out.getpixel((0, 0))[0] > 200
        assert own.post("/api/tool", files={"image": ("i.png", buf.getvalue(), "image/png")}, data={"name": "yok"}).status_code == 404
        assert own.delete("/api/tools/kirmizi-cerceve", headers={"origin": "https://evil.example"}).status_code == 403
        assert own.delete("/api/tools/kirmizi-cerceve").status_code == 200
    finally:
        backend.app.state._state.clear()
        backend.app.state._state.update(before)
