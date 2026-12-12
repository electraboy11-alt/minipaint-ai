"""Training mode (tuning.py): the search beats the settings in use, never leaves the ranges,
puts every setting back after a try, and keeps the chosen values as defaults."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app as backend
import local_ai
import tuning

GOAL = {"strength": 0.9, "alike": 0.4, "fade": 0.1, "pose_scale": 0.6, "reach": 0.05}


@pytest.fixture
def fake(monkeypatch):
    """A feature whose result is scored by how near the settings in use were to GOAL."""
    monkeypatch.setattr(tuning, "reference", lambda mode, ex: None)
    monkeypatch.setattr(tuning, "judge_reference", lambda mode, ex: None)
    seen = []

    def make(mode, ex):
        seen.append(tuning.current(mode))
        make.speeds.append((local_ai.speed_override, local_ai.side_override))
        return Image.new("RGB", (8, 8))

    make.speeds = []

    def score(mode, out, ex):
        miss = sum(abs(seen[-1][k] - GOAL[k]) / (hi - lo) for k, (_, _, lo, hi) in tuning.SPACES[mode].items())
        return {"identity": 1 - miss / 5, "score": 1 - miss / 5}

    monkeypatch.setattr(tuning, "score", score)
    return make


def test_the_search_beats_the_settings_in_use_and_puts_them_back(fake):
    before = tuning.current("expression")
    found = tuning.run("expression", [{"image": None}], 25, make=fake)
    assert tuning.current("expression") == before and local_ai.speed_override is None
    assert found["results"][0]["score"] > found["baseline"]
    assert [r["score"] for r in found["results"]] == sorted((r["score"] for r in found["results"]), reverse=True)
    # The tries are drawn small and fast; the best and the settings in use again as the user has it.
    tries, again = fake.speeds[:25], fake.speeds[25:]
    assert all(s == ("fast", tuning.TRY_SIDE) for s in tries)
    assert again and all(s == (None, None) for s in again)
    assert local_ai.side_override is None
    for r in found["results"]:
        for k, (_, _, lo, hi) in tuning.SPACES["expression"].items():
            assert lo <= r["values"][k] <= hi


def test_a_failing_try_scores_nothing_and_the_search_goes_on(fake):
    calls = []

    def make(mode, ex):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("out of memory")
        return fake(mode, ex)

    found = tuning.run("expression", [{"image": None}], 4, make=make)
    assert len(found["results"]) == 3 and len(calls) > 4  # 4 tries, then the best made again


def test_saved_values_are_held_to_their_ranges_and_can_be_removed(tmp_path):
    path = str(tmp_path / "tuned.json")
    tuning.save("swap", {"redraw_strength": 9, "blend": 0.2, "rm -rf": 1}, path)
    assert tuning.saved("swap", path) == {"redraw_strength": 0.85, "blend": 0.2}
    with tuning.applied("swap", tuning.saved("swap", path)):
        assert local_ai.REDRAW_STRENGTH == 0.85
    assert local_ai.REDRAW_STRENGTH != 0.85
    tuning.save("swap", None, path)
    assert tuning.saved("swap", path) == {}


def test_the_natural_profile_goes_over_the_saved_swap_settings_only_when_switched_on(tmp_path, monkeypatch):
    path = str(tmp_path / "tuned.json")
    tuning.save("swap", {"redraw_strength": 0.83, "blend": 0.23, "pose_scale": 1.55, "tone": 0.97}, path)
    tuning.save("expression", {"strength": 0.9}, path)
    monkeypatch.delenv("LOCAL_SWAP_PROFILE", raising=False)
    assert tuning.in_use("swap", path) == tuning.saved("swap", path)  # off: as trained
    monkeypatch.setenv("LOCAL_SWAP_PROFILE", "bogus")
    assert tuning.profile() is None and tuning.in_use("swap", path) == tuning.saved("swap", path)
    monkeypatch.setenv("LOCAL_SWAP_PROFILE", " Natural ")
    on = tuning.in_use("swap", path)
    assert on["redraw_strength"] < 0.83 and on["pose_scale"] < 1.55 and on["blend"] < 0.23
    assert on["tone"] == 0.97  # what the profile does not name stays as trained
    assert tuning.in_use("expression", path) == tuning.saved("expression", path)  # the swap alone
    assert tuning.saved("swap", path)["redraw_strength"] == 0.83  # tuned.json is not changed


def test_similarity_rises_as_the_result_nears_the_target():
    rng = np.random.default_rng(3)
    target = Image.fromarray(rng.integers(0, 255, (200, 300, 3), dtype=np.uint8))
    near = Image.fromarray(np.clip(np.asarray(target, int) + rng.integers(-10, 10, (200, 300, 3)), 0, 255).astype(np.uint8))
    far = Image.fromarray(rng.integers(0, 255, (200, 300, 3), dtype=np.uint8))
    box = (100, 50, 180, 150)
    a, b = tuning.similarity(near, target, box), tuning.similarity(far, target, box)
    assert a["scene"] > b["scene"] and a["face"] > b["face"]


def png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_the_page_starts_training_follows_it_and_keeps_a_chosen_result(tmp_path, monkeypatch):
    before = dict(backend.app.state._state)
    env = tmp_path / ".env"
    env.write_text("AI_PROVIDER=local\n", encoding="utf-8")
    backend.app.state.env_path = str(env)
    backend.app.state.tuned_path = str(tmp_path / "tuned.json")
    kept = str(tmp_path / "tune-results.json")
    backend.app.state.tune_results_path = kept
    backend.app.state.tuning = {"running": False, "mode": None, "error": None, "baseline": None, "results": []}
    asked = []

    class Local:
        def tune(self, mode, examples, trials):
            asked.append((mode, len(examples), trials, examples[0]["target"] is not None, examples[0]["hair"]))
            return {"baseline": 0.5, "results": [{"values": {"strength": 0.9}, "score": 0.7, "parts": {}, "images": []}]}

        def progress(self):
            return {}

    backend.app.state.local = Local()
    try:
        own = TestClient(backend.app, base_url="http://localhost:8787")
        photo = png(Image.new("RGB", (64, 64), (100, 120, 140)))
        files = [("images", ("a.png", photo, "image/png")), ("targets", ("t.png", photo, "image/png"))]
        assert own.post("/api/tune", data={"mode": "expression", "trials": "5"}, files=files, headers={"origin": "https://evil.example"}).status_code == 403
        assert own.post("/api/tune", data={"mode": "swap"}, files=files).status_code == 422  # no face photo
        assert own.post("/api/tune", data={"mode": "expression", "hair": "mohawk:green"}, files=files).status_code == 422
        # the hair profile reaches the tries, as it reaches a real swap
        assert own.post("/api/tune", data={"mode": "expression", "trials": "5", "hair": "short-curly:black"}, files=files).json() == {"started": True}
        import time
        for _ in range(50):
            if not own.get("/api/tune").json()["running"]:
                break
            time.sleep(0.05)
        status = own.get("/api/tune").json()
        assert asked == [("expression", 1, 5, True, "short-curly:black")] and status["results"][0]["score"] == 0.7
        # a restart (or an update) before choosing finds the same results again
        again = backend._last_tuning(kept)
        assert again["mode"] == "expression" and again["results"] == status["results"] and not again["running"]
        assert backend._last_tuning(str(tmp_path / "none.json"))["results"] == []
        assert own.post("/api/tune/choose", json={"mode": "expression", "index": 3}).status_code == 422
        assert own.post("/api/tune/choose", json={"mode": "expression", "index": 0}).json()["saved"] == {"strength": 0.9}
        assert own.post("/api/tune/choose", json={"mode": "expression"}).json()["saved"] == {}
    finally:
        backend.app.state._state.clear()
        backend.app.state._state.update(before)


def test_the_best_is_ranked_by_how_it_comes_out_at_the_users_own_size(fake, monkeypatch):
    """A setting that wins small but loses at full size is not shown first."""
    def score(mode, out, ex):
        values = tuning.current(mode)
        small = local_ai.side_override is not None
        # Small, higher strength looks better; at full size, lower strength does.
        value = values["strength"] if small else 1 - values["strength"]
        return {"identity": value, "score": value}

    monkeypatch.setattr(tuning, "score", score)
    found = tuning.run("expression", [{"image": None}], 12, make=fake)
    best = found["results"][0]
    assert best["score"] >= found["baseline"]
    assert best["values"]["strength"] == min(r["values"]["strength"] for r in found["results"])


def test_a_face_only_arcface_finds_alike_scores_lower_once_the_independent_judge_disagrees(monkeypatch):
    import numpy as np

    import faces
    import faceswap

    one, other = np.eye(512, dtype=np.float32)[0], np.eye(512, dtype=np.float32)[1]
    monkeypatch.setattr(faces, "find", lambda im: [{"x": 0, "y": 0, "w": 8, "h": 8, "kps": [[0, 0]] * 5}])
    monkeypatch.setattr(faceswap, "face_id", lambda rgb, kps: one)  # ArcFace: just like the person
    monkeypatch.setattr(faceswap, "judge_id", lambda rgb, kps: other)  # SFace: not like them at all
    monkeypatch.setattr(faceswap, "face_detail", lambda rgb, kps: 3.0)
    out = Image.new("RGB", (8, 8))
    alone = tuning.score("swap", out, {"who": one})
    judged = tuning.score("swap", out, {"who": one, "judge": one})
    assert "judge" not in alone and judged["judge"] < judged["identity"]
    assert judged["score"] < alone["score"]
