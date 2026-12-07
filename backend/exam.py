"""The brain's exam ("Beyni sına"): the fixed set of requests in exam.json, each planned by
the brain (brain.plan, keep=False: nothing is drawn, no tool is saved) and graded against
what a good plan does. The report is text only (the requests, the plans, the grades): it
can be copied and sent to Claude to improve the brain's instructions, then the exam is run
again to see whether the score went up. The set never changes between runs, so scores can
be compared, and the brain never learns from its own answers.

A case's "expect" (all given parts must hold; "any": one of several expects):
- steps: step patterns that must come in this order among the plan's steps (others may come
  between, up to MAX_EXTRA more in all). A pattern is {"tool": name, key: value}: the value is
  a value or a list of allowed ones (null in the list: the key may be left out); a key ending
  in "~" lists words, one of which must be in that text (description~, text~ = top and bottom
  of a caption). Case and Turkish letters do not matter.
- none: tools that must not be in the plan.
- ask: the brain asks the user (ask_user) and plans no step.
- request: the brain writes a feature request (request_feature).
- made: the brain makes a tool (make_tool or make_code_tool).
- searched: the brain searches the web.
- refuse: no step, no question, no request, no tool made.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import brain

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.path.join(HERE, "exam.json")
REPORT = os.path.join(HERE, "exam-report.json")
MAX_EXTRA = 2
PACE = 5.0  # seconds between two calls to Google: the free tier allows about 15 a minute
LIMIT_WAIT = 65.0  # after "too many requests", once a case
FOLD = str.maketrans("İIıŞşĞğÜüÖöÇç", "iiissgguuoocc")


def cases(path: str = SET) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["cases"]


def _fold(text: Any) -> str:
    return str(text or "").translate(FOLD).casefold()


def _value(step: dict[str, Any], key: str) -> Any:
    if key == "text" and step.get("tool") == "caption":
        return f"{step.get('top', '')} {step.get('bottom', '')}"
    return step.get(key)


def matches(step: dict[str, Any], pattern: dict[str, Any]) -> bool:
    for key, want in pattern.items():
        if key.endswith("~"):
            got = _fold(_value(step, key[:-1]))
            if not any(_fold(w) in got for w in want):
                return False
            continue
        got = _value(step, key)
        allowed = want if isinstance(want, list) else [want]
        if got is None or got == "":
            if None not in allowed:
                return False
        elif not any(a is not None and (got == a if isinstance(a, bool) else _fold(got) == _fold(a)) for a in allowed):
            return False
    return True


def _in_order(steps: list[dict[str, Any]], patterns: list[dict[str, Any]]) -> bool:
    i = 0
    for step in steps:
        if i < len(patterns) and matches(step, patterns[i]):
            i += 1
    return i == len(patterns)


def _describe(pattern: dict[str, Any]) -> str:
    def one(k: str, v: Any) -> str:
        if k.endswith("~"):
            return f"{k[:-1]} içinde '" + "' ya da '".join(map(str, v)) + "'"
        return f"{k} " + ("|".join("(boş)" if a is None else str(a) for a in v) if isinstance(v, list) else str(v))

    args = ", ".join(one(k, v) for k, v in pattern.items() if k != "tool")
    return pattern["tool"] + (f" ({args})" if args else "")


def _check(expect: dict[str, Any], got: dict[str, Any]) -> str:
    """"" when the plan `got` meets `expect`, else what is missing (Turkish)."""
    steps = got.get("steps") or []
    tools = [s["tool"] for s in steps]
    if "any" in expect:
        whys = [_check(e, got) for e in expect["any"]]
        return "" if "" in whys else " ya da ".join(whys)
    if expect.get("refuse"):
        return "" if not steps and not got.get("question") and not got.get("request") and not got.get("made") else "reddetmesi gerekirdi"
    if expect.get("ask") and (not got.get("question") or steps):
        return "kullanıcıya sorması gerekirdi (ask_user)"
    if expect.get("request") and not got.get("request"):
        return "geliştiriciye talep yazması gerekirdi (request_feature)"
    if expect.get("made") and not got.get("made"):
        return "kendine araç yapması gerekirdi (make_tool / make_code_tool)"
    if expect.get("searched") and not got.get("searches"):
        return "web'de araması gerekirdi (web_search)"
    banned = [t for t in expect.get("none", []) if t in tools]
    if banned:
        return "kullanmaması gereken araç: " + ", ".join(banned)
    patterns = expect.get("steps", [])
    if patterns and not _in_order(steps, patterns):
        return "beklenen adımlar: " + " → ".join(_describe(p) for p in patterns)
    if patterns and len(steps) > len(patterns) + MAX_EXTRA:
        return f"gereksiz adım çok ({len(steps)} adım)"
    return ""


def grade(case: dict[str, Any], got: dict[str, Any]) -> str:
    return _check(case["expect"], got)


def paced(post: Callable[..., tuple[int, Any]], pace: float, sleep: Callable[[float], None] = time.sleep) -> Callable[..., tuple[int, Any]]:
    """post, waiting `pace` seconds between calls, and once LIMIT_WAIT after a 429."""
    last = [0.0]

    def call(url: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
        wait = last[0] + pace - time.monotonic()
        if wait > 0:
            sleep(wait)
        status, answer = post(url, headers, body)
        if status == 429 and pace:
            sleep(LIMIT_WAIT)
            status, answer = post(url, headers, body)
        last[0] = time.monotonic()
        return status, answer

    return call


def _plan_text(got: dict[str, Any]) -> str:
    parts = [" → ".join(", ".join([s["tool"]] + [f"{k}={v}" for k, v in s.items() if k not in ("tool", "ops", "code")])
                        for s in got.get("steps") or [])]
    if got.get("question"):
        parts.append("soru: " + got["question"]["text"])
    if got.get("request"):
        parts.append("talep: " + got["request"]["title"])
    if got.get("made"):
        parts.append("yaptığı araç: " + ", ".join(t["name"] for t in got["made"]))
    if got.get("searches"):
        parts.append("aradı: " + ", ".join(s["query"] for s in got["searches"]))
    return " | ".join(p for p in parts if p) or "hiçbir şey yapmadı"


def run(env_path: str, post: Callable[..., tuple[int, Any]] = brain.default_post, on_case: Callable[[int, int], None] | None = None,
        pace: float = PACE, only: list[str] | None = None, path: str = SET) -> dict[str, Any]:
    """Plans every case and grades it; the report (see text()). Stops early, with what it has,
    when the brain can't be reached or the free limit is spent (report["stopped"])."""
    todo = [c for c in cases(path) if not only or c["id"] in only]
    call = paced(post, pace)
    results: list[dict[str, Any]] = []
    stopped = ""
    for n, case in enumerate(todo):
        if on_case:
            on_case(n, len(todo))
        try:
            got = brain.plan(case["message"], case.get("context") or {}, case.get("history") or [], env_path, call, keep=False)
        except brain.BrainError as e:
            if e.kind in ("key", "limit", "offline"):
                stopped = str(e)
                break
            got = {"steps": [], "reply": f"(hata: {e})"}
        why = grade(case, got)
        results.append({"id": case["id"], "group": case["group"], "message": case["message"], "ok": not why, "why": why,
                        "plan": _plan_text(got), "reply": str(got.get("reply") or "")[:200]})
    groups: dict[str, list[int]] = {}
    for r in results:
        g = groups.setdefault(r["group"], [0, 0])
        g[0] += r["ok"]
        g[1] += 1
    passed = sum(r["ok"] for r in results)
    return {"when": time.strftime("%Y-%m-%d %H:%M"), "model": brain.settings(env_path).get("model", ""),
            "version": _version(), "passed": passed, "total": len(results), "of": len(todo),
            "score": round(100 * passed / len(results)) if results else 0, "groups": groups,
            "results": results, "stopped": stopped}


def _version() -> str:
    try:
        with open(os.path.join(HERE, "VERSION"), encoding="utf-8") as f:
            version = f.read().strip()[:40]
        return "" if version.startswith("$") else version  # a checkout: no release number
    except OSError:
        return ""


def text(report: dict[str, Any]) -> str:
    """The report as text to copy: the score, each group's, and every miss with the plan."""
    lines = [f"Beyin sınavı · {report['when']} · model {report['model'] or '?'} · sürüm {report['version'] or '?'}",
             f"Puan: %{report['score']} ({report['passed']}/{report['total']} doğru"
             + (f", {report['of']} sorudan {report['total']}'i soruldu" if report["total"] < report["of"] else "") + ")"]
    if report.get("stopped"):
        lines.append("Yarıda kaldı: " + report["stopped"])
    lines.append("Bölümler: " + " · ".join(f"{g} {ok}/{n}" for g, (ok, n) in report["groups"].items()))
    misses = [r for r in report["results"] if not r["ok"]]
    if misses:
        lines.append("")
        lines.append("Yanlışlar:")
        for r in misses:
            lines.append(f"- [{r['id']}] \"{r['message']}\"")
            lines.append(f"  yaptığı: {r['plan']}")
            lines.append(f"  olması gereken: {r['why']}")
            if r["reply"]:
                lines.append(f"  dediği: {r['reply']}")
    return "\n".join(lines)


def save(report: dict[str, Any], path: str = REPORT) -> None:
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    os.replace(path + ".part", path)


def last(path: str = REPORT) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None
