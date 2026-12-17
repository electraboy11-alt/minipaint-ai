"""Requests the word rules don't understand, matched by meaning: "bunu spor salonundan çıkmış
gibi yap" is closest to the examples of "kaslı yap" (meaning.json), so the page adds those
words and routes the request again. Only when the match is clear: the best group's example at
least THRESHOLD alike and MARGIN more alike than any other group's; and a request closest to
the "edit" group (whole-picture changes: "kar yağsın", "yanına köpek koy") is matched to none.
Otherwise nothing is matched, and the request goes on as before (the brain, or the
whole-picture edit).

The model: multilingual-e5-small-tur-32768 (alphaedge-ai, a Turkish-trimmed
intfloat/multilingual-e5-small; MIT), about 34M parameters, on the processor, a few
milliseconds a request. It is loaded when needed; on a computer with little memory it is
let go again right after (it holds about 300 MB).

python meaning.py --check measures it on meaning-check.json (sentences not in the examples).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROUTES = os.path.join(HERE, "meaning.json")
CHECK = os.path.join(HERE, "meaning-check.json")
MODEL = "alphaedge-ai/multilingual-e5-small-tur-32768"
NONE = "edit"  # the group of requests that are matched to no tool
# Chosen on meaning-check.json "tune", then measured on "check" (not seen while choosing):
# no request matched to a wrong group in either, about half of the others found.
THRESHOLD = 0.90
MARGIN = 0.015
KEEP_RAM_GB = 12  # with less memory than this, the model is let go after each match

_cache: dict[str, Any] = {}


def routes(path: str = ROUTES) -> dict[str, dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["routes"]


def _embed(texts: list[str]) -> Any:
    import torch

    tok, model = _cache["model"]
    batch = tok(["query: " + t for t in texts], padding=True, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1)
    return torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)


def _load(path: str = ROUTES) -> None:
    if "model" not in _cache:
        from transformers import AutoModel, AutoTokenizer

        _cache["model"] = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
    if _cache.get("path") != path:
        names, examples = [], []
        for name, route in routes(path).items():
            names += [name] * len(route["examples"])
            examples += route["examples"]
        _cache.update(path=path, names=names, examples=_embed(examples))


def unload() -> None:
    _cache.clear()


def scores(texts: list[str], path: str = ROUTES) -> list[list[tuple[str, float]]]:
    """For each text, the groups by how alike their closest example is, the most alike first."""
    _load(path)
    alike = _embed(texts) @ _cache["examples"].T
    out = []
    for row in alike.tolist():
        best: dict[str, float] = {}
        for name, value in zip(_cache["names"], row):
            best[name] = max(best.get(name, -1.0), value)
        out.append(sorted(best.items(), key=lambda kv: -kv[1]))
    return out


def pick(ranked: list[tuple[str, float]], threshold: float = THRESHOLD, margin: float = MARGIN) -> str | None:
    """The group a request is matched to, from its scores(); None when it is not clear."""
    (name, score), (_, second) = ranked[0], ranked[1] if len(ranked) > 1 else ("", -1.0)
    if name == NONE or score < threshold or score - second < margin:
        return None
    return name


def match(text: str, path: str = ROUTES) -> dict[str, Any] | None:
    """{"route", "say", "score"} for a clear match of text, else None."""
    text = " ".join(str(text).split())[:300]
    if not text:
        return None
    try:
        ranked = scores([text], path)[0]
    finally:
        import local_ai

        if local_ai.total_ram_gb() < KEEP_RAM_GB:
            model = _cache.pop("model", None)
            _cache.pop("path", None)
            del model
    name = pick(ranked)
    if name is None:
        return None
    return {"route": name, "say": routes(path)[name]["say"], "score": round(ranked[0][1], 3)}


def check(path: str = CHECK) -> dict[str, Any]:
    """How the sentences of meaning-check.json are matched: right, wrong, left (not matched)."""
    with open(path, encoding="utf-8") as f:
        sets = json.load(f)
    report: dict[str, Any] = {}
    for part in ("tune", "check"):
        rows = sets[part]
        ranked = scores([q for q, _ in rows])
        right = wrong = left = 0
        misses = []
        for (q, want), r in zip(rows, ranked):
            got = pick(r)
            if got is None:
                right += want is None
                left += want is not None
            elif got == want:
                right += 1
            else:
                wrong += 1
                misses.append(f"{q} -> {got} (olması gereken: {want})")
        report[part] = {"right": right, "wrong": wrong, "left": left, "of": len(rows), "misses": misses}
    return report


if __name__ == "__main__" and "--check" in sys.argv:
    print(json.dumps(check(), ensure_ascii=False, indent=1))
