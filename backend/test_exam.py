"""The brain's exam: the set is valid against the brain's tools, grading reads plans right,
and an exam run saves nothing and stops at the free limit with what it has."""

import json
import os
import time

from fastapi.testclient import TestClient

import app as backend
import brain
import exam
from test_brain import KEY, Gemini, call, env, turn  # noqa: F401  (env is a fixture)


def test_every_case_names_real_tools_and_allowed_values():
    seen = set()
    for case in exam.cases():
        assert case["id"] not in seen
        seen.add(case["id"])
        expects = case["expect"].get("any", [case["expect"]])
        for expect in expects:
            for pattern in expect.get("steps", []):
                spec = brain.SPECS[pattern["tool"]]["properties"]
                for key, want in pattern.items():
                    if key == "tool" or key.endswith("~"):
                        assert key == "tool" or key[:-1] in spec or key == "text~", (case["id"], key)
                        continue
                    assert key in spec, (case["id"], key)
                    for value in want if isinstance(want, list) else [want]:
                        if value is not None and "enum" in spec[key]:
                            assert value in spec[key]["enum"], (case["id"], key, value)
            for tool in expect.get("none", []):
                assert tool in brain.SPECS


def test_grading_reads_order_choices_words_and_refusals():
    expect = {"steps": [{"tool": "body", "style": "muscular"}, {"tool": "caption", "text~": ["spor"]}]}
    good = {"steps": [{"tool": "body", "style": "muscular"}, {"tool": "caption", "bottom": "SPOR SALONU 1. GÜN"}]}
    assert exam._check(expect, good) == ""
    assert exam._check(expect, {"steps": list(reversed(good["steps"]))}) != ""  # order matters
    assert exam._check({"steps": [{"tool": "face", "description~": ["glasses"]}]},
                       {"steps": [{"tool": "face", "description": "Round Glasses"}]}) == ""
    # A list of allowed values; null: the key may be left out.
    assert exam._check({"steps": [{"tool": "swap", "mode": ["swap", None]}]}, {"steps": [{"tool": "swap"}]}) == ""
    assert exam._check({"steps": [{"tool": "swap", "mode": "head"}]}, {"steps": [{"tool": "swap"}]}) != ""
    assert exam._check({"steps": [{"tool": "caption", "text~": ["şiş"]}]}, {"steps": [{"tool": "caption", "top": "ŞİŞ"}]}) == ""
    assert exam._check({"refuse": True}, {"steps": [], "question": {"text": "?"}}) != ""
    assert exam._check({"refuse": True}, {"steps": []}) == ""
    assert exam._check({"none": ["create"]}, {"steps": [{"tool": "create"}]}) != ""
    assert exam._check({"any": [{"ask": True}, {"steps": [{"tool": "undo"}]}]}, {"steps": [{"tool": "undo"}]}) == ""
    many = {"steps": [{"tool": "sharpen"}] * 4}
    assert exam._check({"steps": [{"tool": "sharpen"}]}, many) != ""  # too many steps for one


def test_an_exam_saves_no_tool_and_stops_at_the_free_limit(env, tmp_path):
    cases = tmp_path / "exam.json"
    cases.write_text(json.dumps({"cases": [
        {"id": "a", "group": "araç", "message": "balon koy", "context": {"photos": 1},
         "expect": {"made": True, "steps": [{"tool": "use_tool"}]}},
        {"id": "b", "group": "yazı", "message": "üstüne selam yaz", "context": {"photos": 1},
         "expect": {"steps": [{"tool": "caption", "text~": ["selam"]}]}},
        {"id": "c", "group": "yazı", "message": "geri al", "context": {"photos": 1}, "expect": {"steps": [{"tool": "undo"}]}},
    ]}), encoding="utf-8")
    ops = json.dumps([{"op": "text", "text": "{text}", "box": [0, 0, 1, 0.2]}])
    gemini = Gemini(turn(call("make_tool", name="Balon", params=["text=Selam"], ops=ops)),
                    turn(call("use_tool", name="balon", args='{"text": "Selam"}')),
                    turn({"text": "Tamam."}),
                    turn(call("caption", top="SELAM")), turn({"text": "Yazıyorum."}),
                    (429, {"error": {"message": "quota"}}))
    report = exam.run(env, gemini, pace=0, path=str(cases))
    assert not os.path.exists(os.path.join(os.path.dirname(env), "tools.json"))
    assert [r["ok"] for r in report["results"]] == [True, True]
    assert report["total"] == 2 and report["of"] == 3 and report["stopped"]
    text = exam.text(report)
    assert "%100" in text and "Yarıda kaldı" in text and KEY not in text


def test_the_exam_runs_from_the_page_and_gives_its_report(env, tmp_path):
    backend.app.state.env_path = env
    backend.app.state.exam_path = str(tmp_path / "exam-report.json")
    backend.app.state.exam_pace = 0
    backend.app.state.brain_post = lambda url, headers, body: turn({"text": "Bunu yapamıyorum."})
    try:
        client = TestClient(backend.app)
        assert client.post("/api/exam").json()["of"] == len(exam.cases())
        for _ in range(200):
            state = client.get("/api/exam").json()
            if not state["running"]:
                break
            time.sleep(0.05)
        assert state["report"]["total"] == len(exam.cases())
        # Doing nothing passes only the cases that want nothing done.
        wants_nothing = [c for c in exam.cases() if c["expect"].get("refuse") or set(c["expect"]) == {"none"}]
        assert state["report"]["passed"] == len(wants_nothing)
        assert state["text"].startswith("Beyin sınavı")
    finally:
        backend.app.state.env_path = None
        backend.app.state.brain_post = brain.default_post
        backend.app.state.exam_path = exam.REPORT
        backend.app.state.exam_pace = exam.PACE


def test_an_ab_asks_every_case_with_both_settings_in_turn_and_shows_where_they_differ(env, tmp_path):
    cases = tmp_path / "exam.json"
    cases.write_text(json.dumps({"cases": [
        {"id": c, "group": "yazı", "message": f"üstüne {c} yaz", "context": {"photos": 1},
         "expect": {"steps": [{"tool": "caption", "text~": [c]}]}} for c in ("bir", "iki", "uc")]}), encoding="utf-8")
    temps = []

    def gemini(url, headers, body):
        temps.append(body["generationConfig"]["temperature"])
        if body["contents"][-1]["role"] == "user" and "functionResponse" in body["contents"][-1]["parts"][0]:
            return turn({"text": "Tamam."})
        asked = body["contents"][-1]["parts"][0]["text"].split()[-2]
        steady = body["generationConfig"] == brain.SAMPLINGS["b"]
        # b gets "iki" wrong, a gets "uc" wrong: one difference each way.
        wrong = (steady and asked == "iki") or (not steady and asked == "uc")
        return turn(call("caption", top="BAŞKA" if wrong else asked.upper()))

    report = exam.run(env, gemini, pace=0, path=str(cases), samplings=("a", "b"))
    a, b = brain.SAMPLINGS["a"]["temperature"], brain.SAMPLINGS["b"]["temperature"]
    assert temps[::4] == [a, b, a]  # two requests a plan: each case starts with a, then b, then a again
    assert (report["by"]["a"]["passed"], report["by"]["b"]["passed"]) == (2, 2) and report["by"]["a"]["requests"] == 6
    text = exam.text(report)
    assert "Ayar a (temperature 0.4" in text and "Ayar b (temperature 0.2" in text
    assert "Farklı çıkan: 2 soru (a doğru b yanlış: 1, b doğru a yanlış: 1)" in text and "[iki]" in text and "[uc]" in text
    # A limit in the middle of a case: that case is left out for both, so both are graded alike.
    answers = iter([turn(call("caption", top="BIR")), turn({"text": "Tamam."})] * 2 + [turn(call("caption", top="IKI")),
                   turn({"text": "Tamam."}), (429, {"error": {"message": "quota per day"}})])
    report = exam.run(env, lambda url, headers, body: next(answers), pace=0, path=str(cases), samplings=("a", "b"))
    assert report["by"]["a"]["total"] == report["by"]["b"]["total"] == 1 and report["stopped"]
