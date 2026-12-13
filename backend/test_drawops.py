"""The brain's tools (drawops.py): only the fixed ops, every value checked, drawn where the
anchor says; and the endpoints that keep and run them."""

import base64
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import app as backend
import drawops
import store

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


def test_a_tool_of_the_same_name_is_never_replaced_and_a_broken_entry_is_never_run(tmp_path):
    env = str(tmp_path / ".env")
    drawops.save(env, BALLOON)
    before = (tmp_path / "tools.json").read_bytes()
    with pytest.raises(store.Exists) as asked:  # not saved unasked: the user chooses
        drawops.save(env, {**BALLOON, "description": "yeni"})
    assert asked.value.rid == "konusma-balonu" and (tmp_path / "tools.json").read_bytes() == before
    second = drawops.save(env, {**BALLOON, "description": "yeni"}, "new")
    third = drawops.save(env, {**BALLOON, "name": "KONUŞMA BALONU"}, "new")
    assert second["name"] == "Konuşma balonu-2" and third["name"] == "KONUŞMA BALONU-3"
    kept = json.loads((tmp_path / "tools.json").read_text(encoding="utf-8"))
    kept.append({"id": "kotu", "name": "Kötü", "ops": [{"op": "exec"}]})
    (tmp_path / "tools.json").write_text(json.dumps(kept), encoding="utf-8")
    tools = drawops.all_tools(env)
    assert [t["name"] for t in tools] == ["Konuşma balonu", "Konuşma balonu-2", "KONUŞMA BALONU-3"]
    assert tools[0]["description"] != "yeni" and tools[1]["description"] == "yeni"  # the first one kept as it was
    assert drawops.find(env, "konuşma balonu")["id"] == drawops.find(env, "konusma-balonu")["id"] == "konusma-balonu"
    long = drawops.save(env, {**BALLOON, "name": "x" * 40})
    assert drawops.save(env, {**BALLOON, "name": "x" * 40}, "new")["name"] == "x" * 38 + "-2" and len(long["name"]) == 40
    assert drawops.delete(env, "konusma-balonu") and len(drawops.all_tools(env)) == 4


def test_updating_a_tool_replaces_only_that_one_its_version_one_up_and_says_where_it_came_from(tmp_path):
    env = str(tmp_path / ".env")
    first = drawops.save(env, {**BALLOON, "source": "third_party_verified", "test_status": "benchmarked", "version": 9})
    assert (first["version"], first["owner"], first["source"], first["test_status"]) == (1, "user_saved", "generated_local", "untested")
    other = drawops.save(env, {**BALLOON, "name": "Başka"})
    updated = drawops.save(env, {**BALLOON, "description": "yeni"}, "update")
    tools = {t["id"]: t for t in drawops.all_tools(env)}
    assert updated["id"] == first["id"] and updated["version"] == first["version"] + 1 and len(tools) == 2
    assert tools[first["id"]]["description"] == "yeni" and tools[other["id"]]["description"] == other["description"]


def test_a_tool_list_that_cannot_be_read_is_never_written_over(tmp_path):
    """Before, a broken tools.json read as empty and the next save kept only the new tool:
    every saved one was lost. Now saving fails and the file is left as it was."""
    env = str(tmp_path / ".env")
    broken = b'[{"id": "balon", "name": "Balon", "ops": [' + b"x" * 50  # cut short
    (tmp_path / "tools.json").write_bytes(broken)
    assert drawops.all_tools(env) == []  # shown as none, not run
    with pytest.raises(store.Unreadable):
        drawops.save(env, BALLOON)
    with pytest.raises(store.Unreadable):
        drawops.delete(env, "balon")
    assert (tmp_path / "tools.json").read_bytes() == broken


def test_a_save_cut_short_leaves_the_kept_tools_as_they_were(tmp_path, monkeypatch):
    env = str(tmp_path / ".env")
    drawops.save(env, BALLOON)
    before = (tmp_path / "tools.json").read_bytes()

    def cut(*a, **k):
        raise OSError("disk dolu")

    monkeypatch.setattr(store.os, "replace", cut)
    with pytest.raises(OSError):
        drawops.save(env, {**BALLOON, "name": "Başka"})
    assert (tmp_path / "tools.json").read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["tools.json"]  # no half-written file left


def test_a_third_party_tool_runs_only_with_its_licence_checked(tmp_path):
    env = str(tmp_path / ".env")
    tool = {**BALLOON, "id": "x", "source": "third_party_verified"}
    entries = [{**tool, "license_status": "unclear"},
               {**tool, "id": "y", "license_status": "verified"},  # said, not shown: no licence or link
               {**tool, "id": "z", "license_status": "verified", "license_name": "MIT", "source_url": "https://example.com/LICENSE"},
               {**BALLOON, "id": "w", "name": "Eski"}]  # saved before this: what it is, by default
    (tmp_path / "tools.json").write_text(json.dumps(entries), encoding="utf-8")
    tools = {t["id"]: t for t in drawops.all_tools(env)}
    assert set(tools) == {"z", "w"}
    assert tools["z"]["license_name"] == "MIT" and tools["w"]["version"] == 1 and tools["w"]["source"] == "generated_local"


def test_the_page_keeps_tools_from_its_own_origin_and_runs_them(tmp_path):
    before = dict(backend.app.state._state)
    backend.app.state.env_path = str(tmp_path / ".env")
    try:
        own = TestClient(backend.app, base_url="http://localhost:8787")
        frame = {"name": "Kırmızı çerçeve", "ops": [{"op": "pad", "size": 0.05, "colour": "red"}]}
        assert own.post("/api/tools", json=frame, headers={"origin": "https://evil.example"}).status_code == 403
        assert own.post("/api/tools", json={"name": "x y", "ops": [{"op": "exec"}]}).status_code == 422
        assert own.post("/api/tools", json=frame).status_code == 200
        again = own.post("/api/tools", json=frame)
        assert again.status_code == 409 and again.json()["detail"]["id"] == "kirmizi-cerceve"  # asked, not saved
        assert [t["name"] for t in own.get("/api/tools").json()["tools"]] == ["Kırmızı çerçeve"]
        assert own.post("/api/tools", json={**frame, "mode": "update"}).json()["tool"]["version"] == 2
        buf = io.BytesIO()
        photo().save(buf, "PNG")
        r = own.post("/api/tool", files={"image": ("i.png", buf.getvalue(), "image/png")}, data={"name": "Kırmızı çerçeve"})
        out = Image.open(io.BytesIO(base64.b64decode(r.json()["image"])))
        assert out.width > 600 and out.getpixel((0, 0))[0] > 200
        assert own.post("/api/tool", files={"image": ("i.png", buf.getvalue(), "image/png")}, data={"name": "yok"}).status_code == 404
        wrong = own.post("/api/tool", files={"image": ("i.png", buf.getvalue(), "image/png")},
                         data={"name": "Kırmızı çerçeve", "args": '{"renk": "mavi"}'})
        assert wrong.status_code == 422 and "renk" in wrong.json()["detail"]  # not run silently with its defaults
        # A tool the brain made for one request, not saved: run from its definition, checked the same way.
        made = {"name": "Mavi çerçeve", "ops": [{"op": "pad", "size": 0.05, "colour": "blue"}]}
        r = own.post("/api/tool", files={"image": ("i.png", buf.getvalue(), "image/png")},
                     data={"name": "Mavi çerçeve", "tool": json.dumps(made)})
        assert Image.open(io.BytesIO(base64.b64decode(r.json()["image"]))).getpixel((0, 0))[2] > 200
        for bad in ('{"name": "Kötü", "ops": [{"op": "exec"}]}', "not json"):
            r = own.post("/api/tool", files={"image": ("i.png", buf.getvalue(), "image/png")}, data={"name": "Kötü", "tool": bad})
            assert r.status_code == 422
        assert [t["name"] for t in own.get("/api/tools").json()["tools"]] == ["Kırmızı çerçeve"]  # nothing saved by running
        assert own.delete("/api/tools/kirmizi-cerceve", headers={"origin": "https://evil.example"}).status_code == 403
        assert own.delete("/api/tools/kirmizi-cerceve").status_code == 200
    finally:
        backend.app.state._state.clear()
        backend.app.state._state.update(before)


def test_a_speech_bubble_stays_in_its_box_and_its_tail_reaches_the_point():
    before = photo()
    tool = {"name": "Balon", "ops": [{"op": "bubble", "kind": "speech", "box": [0.5, 0.1, 0.9, 0.4], "tail": [0.3, 0.8]}]}
    moved = changed(before, drawops.run(before, tool))
    ys, xs = np.nonzero(moved)
    assert xs.max() <= 0.9 * 600 + 6 and ys.min() >= 0.1 * 500 - 6
    assert moved[int(0.8 * 500) - 8:int(0.8 * 500) + 2, int(0.3 * 600) - 8:int(0.3 * 600) + 8].any()  # the tail's tip
    assert not moved[:, :int(0.25 * 600)].any()


def test_pixelate_censors_only_its_box():
    rng = np.random.default_rng(1)
    before = Image.fromarray(rng.integers(0, 255, (500, 600, 3), dtype=np.uint8))
    out = drawops.run(before, {"name": "Sansür", "ops": [{"op": "pixelate", "box": [0.2, 0.2, 0.6, 0.6], "size": 0.05}]})
    a, b = np.asarray(before), np.asarray(out)
    inside = b[110:290, 130:350].reshape(-1, 3)
    assert len(np.unique(inside, axis=0)) < len(np.unique(a[110:290, 130:350].reshape(-1, 3), axis=0)) / 50
    assert (a[400:, :] == b[400:, :]).all()


def test_copy_puts_the_part_where_it_is_sent():
    before = photo()
    ImageDraw.Draw(before).rectangle([100, 100, 150, 150], fill=(255, 0, 0))
    out = drawops.run(before, {"name": "Kopya", "ops": [{"op": "copy", "box": [100 / 600, 100 / 500, 150 / 600, 150 / 500], "to": [0.7, 0.7]}]})
    assert out.getpixel((round(0.7 * 600) + 20, round(0.7 * 500) + 20))[0] > 200 and out.getpixel((120, 120))[0] > 200


@pytest.mark.parametrize("op, says", [
    ({"op": "bubble", "kind": "scream", "box": [0, 0, 1, 1]}, "speech or thought"),
    ({"op": "filter", "kind": "os.system"}, "kind must be one of"),
    ({"op": "gradient", "direction": "sideways"}, "direction"),
    ({"op": "copy", "box": [0, 0, 1, 1]}, "point"),
])
def test_the_new_ops_refuse_what_they_do_not_know(op, says):
    with pytest.raises(drawops.ToolError, match=says):
        drawops.checked({"name": "x y", "ops": [op]})


@pytest.mark.parametrize("code, says", [
    ("def run(img, args, face)\n    return img", "SyntaxError at line 1"),
    ("x = 1", "define def run"),
    ("def run(img):\n    return img", "exactly three"),
    ("", "empty"),
])
def test_a_python_tool_is_read_never_run_and_its_mistakes_are_said(code, says):
    with pytest.raises(drawops.ToolError, match=says):
        drawops.checked({"name": "Kod", "kind": "python", "code": code})


def test_a_python_tool_is_kept_but_the_backend_does_not_run_it(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr("builtins.exec", lambda *a, **k: ran.append(a))
    tool = drawops.save(str(tmp_path / ".env"), {"name": "Kod", "kind": "python", "code": "def run(img, args, face):\n    return img"})
    assert tool["kind"] == "python" and "return img" in tool["code"]
    with pytest.raises(drawops.ToolError, match="kafes"):
        drawops.run(photo(), tool)
    assert ran == []
