"""Recipes: a named list of steps of the app's own tools (the steps the brain plans, see
brain.TOOLS), kept to run again by name ("önce sonra yap") without the brain and offline.
A recipe holds no code: each step is checked against the tools' schemas when it is saved
and run, and a step of an unknown tool is refused.

The recipes that come with the app (BUILTIN) can't be deleted; the user's own are kept in
backend/recipes.json (a recipe is saved only when the user says so).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import brain

MAX_RECIPES = 50
MAX_STEPS = brain.MAX_STEPS
NOT_IN_RECIPES = {"ask_user", "make_code_tool", "make_tool", "recipe", "request_feature", "undo", "web_search"}

BUILTIN = [
    {"id": "once-sonra", "name": "Önce / Sonra", "aliases": ["önce sonra", "once sonra", "before after"],
     "description": "Kaslı hâli, fotoğrafın kendisiyle yan yana: ÖNCE | SONRA",
     "steps": [{"tool": "body", "style": "muscular", "level": "more"},
               {"tool": "combine", "kind": "side_by_side", "with": "start", "first": "with", "labels": ["ÖNCE", "SONRA"]}]},
    {"id": "beklenti-gercek", "name": "Beklenti / Gerçek", "aliases": ["beklenti gerçek", "beklenti gercek", "expectation reality"],
     "description": "Kaslı hâli ve gerçeği yan yana: BEKLENTİ | GERÇEK",
     "steps": [{"tool": "body", "style": "muscular", "level": "more"},
               {"tool": "combine", "kind": "side_by_side", "with": "start", "first": "current", "labels": ["BEKLENTİ", "GERÇEK"]}]},
]


def _path(env_path: str) -> str:
    return os.path.join(os.path.dirname(env_path) or brain.HERE, "recipes.json")


def _own(env_path: str) -> list[dict[str, Any]]:
    try:
        with open(_path(env_path), encoding="utf-8") as f:
            saved = json.load(f)
        return [r for r in saved if isinstance(r, dict) and r.get("id") and r.get("steps")] if isinstance(saved, list) else []
    except (OSError, ValueError):
        return []


def all_recipes(env_path: str) -> list[dict[str, Any]]:
    """The app's recipes, then the user's own (each with "own": True or False)."""
    return [{**r, "own": False} for r in BUILTIN] + [{**r, "own": True} for r in _own(env_path)]


def checked_steps(steps: Any) -> list[dict[str, Any]]:
    """`steps` checked against the tools (brain.check), or ValueError saying what is wrong."""
    if not isinstance(steps, list) or not steps:
        raise ValueError("tarifte adım yok")
    if len(steps) > MAX_STEPS:
        raise ValueError(f"bir tarif en fazla {MAX_STEPS} adım olabilir")
    out = []
    for n, step in enumerate(steps, 1):
        if not isinstance(step, dict) or step.get("tool") in NOT_IN_RECIPES:
            raise ValueError(f"{n}. adım tarife konamaz")
        good, wrong = brain.check(str(step.get("tool", "")), {k: v for k, v in step.items() if k != "tool"})
        if good is None:
            raise ValueError(f"{n}. adım geçersiz: {wrong}")
        out.append(good)
    return out


def _slug(name: str) -> str:
    folded = name.lower().translate(str.maketrans("çğıöşüâî", "cgiosuai"))
    return re.sub(r"[^a-z0-9]+", "-", folded).strip("-")[:40] or "tarif"


def save(env_path: str, name: str, steps: Any, aliases: list[str] | None = None) -> dict[str, Any]:
    """Saves the user's recipe `name` (replacing one of the same name) and returns it."""
    name = " ".join(str(name).split())[:60]
    if len(name) < 2:
        raise ValueError("tarife bir ad ver")
    good = checked_steps(steps)
    rid = _slug(name)
    if any(r["id"] == rid for r in BUILTIN):
        raise ValueError("bu ad uygulamanın kendi tariflerinden birinin; başka bir ad seç")
    own = [r for r in _own(env_path) if r["id"] != rid]
    if len(own) >= MAX_RECIPES:
        raise ValueError(f"en fazla {MAX_RECIPES} tarif kaydedilebilir; önce birini sil")
    words = [" ".join(str(a).split())[:60] for a in (aliases or []) if str(a).strip()][:5]
    recipe = {"id": rid, "name": name, "aliases": [name.lower()] + [w.lower() for w in words], "steps": good}
    own.append(recipe)
    with open(_path(env_path), "w", encoding="utf-8") as f:
        json.dump(own, f, ensure_ascii=False, indent=1)
    return {**recipe, "own": True}


def delete(env_path: str, rid: str) -> bool:
    """Deletes the user's recipe `rid`; False when there is none (the app's own can't be)."""
    own = _own(env_path)
    kept = [r for r in own if r["id"] != rid]
    if len(kept) == len(own):
        return False
    with open(_path(env_path), "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=1)
    return True
