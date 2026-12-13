"""Recipes: a named list of steps of the app's own tools (the steps the brain plans, see
brain.TOOLS), kept to run again by name ("önce sonra yap") without the brain and offline.
A recipe holds no code: each step is checked against the tools' schemas when it is saved
and run, and a step of an unknown tool is refused.

The recipes that come with the app (BUILTIN) can't be deleted; the user's own are kept in
backend/recipes.json (a recipe is saved only when the user says so).
"""

from __future__ import annotations

import os
from typing import Any

import brain
import store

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
    return [r for r in store.load_quietly(_path(env_path)) if isinstance(r, dict) and r.get("id") and r.get("steps")]


def all_recipes(env_path: str) -> list[dict[str, Any]]:
    """The app's recipes, then the user's own (each with "own": True or False and what it is,
    store.about: version, who made it, how far tested)."""
    return ([{**r, "own": False, **store.about(r, owner="project", source="original_project")} for r in BUILTIN]
            + [{**r, "own": True, **store.about(r)} for r in _own(env_path)])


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
    return store.slug(name, "tarif")


def save(env_path: str, name: str, steps: Any, aliases: list[str] | None = None, mode: str | None = None) -> dict[str, Any]:
    """Saves the user's recipe `name` and returns it. One of the same name is never replaced
    unasked: store.Exists, and the user chooses mode "update" (that one, its version one up)
    or "new" (the next free name, "Pazartesi-2")."""
    if mode not in (None, "new", "update"):
        raise ValueError("mode yalnızca new ya da update olabilir")
    name = " ".join(str(name).split())[:60]
    if len(name) < 2:
        raise ValueError("tarife bir ad ver")
    good = checked_steps(steps)
    if any(r["id"] == _slug(name) for r in BUILTIN):
        raise ValueError("bu ad uygulamanın kendi tariflerinden birinin; başka bir ad seç")
    words = [" ".join(str(a).split())[:60] for a in (aliases or []) if str(a).strip()][:5]

    def how(saved: list[Any]) -> tuple[list[Any], dict[str, Any]]:
        entries = [r for r in saved if isinstance(r, dict)]
        same = next((r for r in entries if str(r.get("id")) == _slug(name)), None)
        if same is not None and mode is None:
            raise store.Exists(str(same.get("id")), str(same.get("name") or name))
        if same is not None and mode == "update":
            try:
                version = store.about(same)["version"]
            except ValueError:
                version = 1
            kept = {"id": str(same.get("id")), "name": name, "aliases": [name.lower()] + [w.lower() for w in words],
                    "steps": good, **store.about({"version": min(store.MAX_VERSION, version + 1)})}
            return [kept if r is same else r for r in saved], kept
        if len(saved) >= MAX_RECIPES:
            raise ValueError(f"en fazla {MAX_RECIPES} tarif kaydedilebilir; önce birini sil")
        ids = {str(r.get("id")) for r in entries} | {r["id"] for r in BUILTIN}
        title, n = name, 1
        while _slug(title) in ids:
            n += 1
            suffix = f"-{n}"
            title = name[:60 - len(suffix)] + suffix
        kept = {"id": _slug(title), "name": title, "aliases": [title.lower()] + [w.lower() for w in words],
                "steps": good, **store.about({})}
        return saved + [kept], kept

    return {**store.change(_path(env_path), how), "own": True}


def delete(env_path: str, rid: str) -> bool:
    """Deletes the user's recipe `rid`; False when there is none (the app's own can't be)."""
    def how(saved: list[Any]) -> tuple[list[Any], bool]:
        left = [r for r in saved if not (isinstance(r, dict) and str(r.get("id")) == rid)]
        return (left, True) if len(left) != len(saved) else (saved, False)

    return store.change(_path(env_path), how)
