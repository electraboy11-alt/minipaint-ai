"""The local image models in a process of their own (started by local_client.py).

A crash inside native code (the graphics driver, running out of memory) ends this process
only; the app reports it and starts a new one. One request per line on stdin, one answer
per line on stdout, both JSON:

    {"op": "generate", "prompt": "...", "size": "1024x1024"}
    {"op": "edit", "prompt": "...", "image": "<base64 PNG>", "mask": "<base64 PNG>" | null,
     "strength": 0.8 | null, "lines": "person" | "photo" | false, "keep_print": bool}
    {"op": "sharpen", "image": "<base64 PNG>"}
    {"op": "meaning", "text": "..."} -> {"ok": true, "match": {"route", "say", "score"} | null} (meaning.py)
    {"op": "erase", "image": "<base64 PNG>", "mask": "<base64 PNG>" | null, "where": "top" | "bottom" | "all"}
    (the mask's painted part, or with no mask the caption found in "where", erased: erase.py)
    {"op": "tune", "mode": "swap" | "expression", "trials": n, "examples": [{"image", "face"?, "target"?, ...}]}
    -> {"trial": i, "of": n, "best": score} lines, then {"ok": true, "baseline", "results"} (tuning.run)
    {"op": "expression", "image": "<base64 PNG>", "expression": local_ai.EXPRESSIONS key, "person", "level"}
    {"op": "swap", "image": "<base64 PNG>", "face": "<base64 PNG>", "everyone": bool,
     "mode": "swap" | "paste" | "head", "person", "source_person": faceswap.PLACES, "both": bool,
     "adjust": {"x", "y", "scale", "angle"} (head), "preview": bool, "keep_hair": bool}
    -> {"stage": "load", "what": "<model>"} and {"progress": 3, "steps": 20} lines, then
       {"ok": true, "image": "<base64 PNG>", "prompt": "<the English prompt used>"}
     | {"ok": false, "error": "..."}

A Turkish prompt is translated to English first (local_ai.english).

Everything else the libraries print goes to stderr, which the app sends to a log file.
"""

from __future__ import annotations

import base64
import faulthandler
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    answers = sys.stdout
    sys.stdout = sys.stderr  # library prints must not mix with the answers
    faulthandler.enable(file=sys.stderr, all_threads=True)

    from PIL import Image

    import local_ai
    import tuning

    def picture(data: str | None) -> Image.Image | None:
        return None if data is None else Image.open(io.BytesIO(base64.b64decode(data)))

    def tell(message: dict) -> None:
        answers.write(json.dumps(message) + "\n")
        answers.flush()

    # Progress lines come before the answer; the app shows them while the user waits.
    local_ai.on_step = lambda step, steps: tell({"progress": step, "steps": steps})
    local_ai.on_stage = lambda stage, what: tell({"stage": stage, "what": what})
    local_ai.gentle()

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            # The OS file lock also covers meaning/erase/tuning and direct test processes:
            # two requests must never load models into this computer at the same time.
            with local_ai._lock:
                try:
                    local_ai.before_request()
                    said: list[str] = []  # what is said under the result (besides a swap's advice)
                    prompt = local_ai.english(req.get("prompt", ""))
                    if req.get("op") == "generate":
                        png = local_ai.generate(prompt, req.get("size", "auto"))
                    elif req.get("op") == "meaning":
                        import meaning

                        tell({"ok": True, "match": meaning.match(str(req.get("text") or ""))})
                        if local_ai.after_request():
                            return 0
                        continue
                    elif req.get("op") == "tune":
                        tell({"ok": True, **tune(req, picture, tell)})
                        if local_ai.after_request():
                            return 0
                        continue
                    elif req.get("op") == "swap":
                        if tuning.profile():
                            local_ai._note(f"swap profile {tuning.profile()}: {tuning.in_use('swap')}")
                        # The user's words for the look, translated once here (local_ai.swap
                        # takes them in English); what the model was told goes back as "prompt".
                        wanted = local_ai.english(str(req.get("edit_prompt") or "").strip())
                        told: list[str] = []
                        with tuning.applied("swap", tuning.in_use("swap")):
                            png = local_ai.swap(picture(req["image"]), picture(req["face"]), bool(req.get("everyone")),
                                                 req.get("mode") or "swap", req.get("person") or None,
                                                 req.get("source_person") or None, bool(req.get("both")),
                                                 req.get("adjust") or None, bool(req.get("preview")),
                                                 [picture(m) for m in req.get("more") or []], req.get("hair") or "",
                                                 picture(req["hair_photo"]) if req.get("hair_photo") else None,
                                                 edit_prompt=wanted, used=told, keep_hair=bool(req.get("keep_hair")))
                        prompt = told[0] if told else ""
                    elif req.get("op") == "expression":
                        with tuning.applied("expression", tuning.saved("expression")):
                            png = local_ai.express(picture(req["image"]), str(req.get("expression") or ""),
                                                   req.get("person") or None, str(req.get("level") or ""))
                    elif req.get("op") == "sharpen":
                        png = local_ai.sharpen(picture(req["image"]))
                    elif req.get("op") == "hair_fix":
                        import hairfix

                        try:
                            png, report = hairfix.fix(picture(req["image"]))
                        except ValueError as e:
                            raise local_ai.Blocked(str(e)) from e  # no face or no hair: said as it is
                        said = [hairfix.words(report)]
                    elif req.get("op") == "erase":
                        import erase

                        if not os.path.isfile(erase.path()) and local_ai.on_stage:
                            local_ai.on_stage("load", "silme modeli")  # fetched once (208 MB)
                        image, mask = picture(req["image"]), picture(req.get("mask"))
                        try:
                            out = erase.erase(image, mask) if mask is not None else erase.erase_text(image, str(req.get("where") or "all"))
                        except erase.EraseError as e:
                            raise local_ai.Blocked(str(e)) from e  # shown to the user as it is
                        png = local_ai._png(out)
                    elif req.get("op") == "edit":
                        png = local_ai.edit(prompt, picture(req["image"]), picture(req.get("mask")), req.get("strength"),
                                             req.get("lines") or False, bool(req.get("keep_print")))
                    else:
                        raise ValueError(f"unknown op {req.get('op')!r}")
                    answer = {"ok": True, "image": base64.b64encode(png).decode("ascii"), "prompt": prompt,
                              "advice": list(local_ai.advice) if req.get("op") == "swap" else said,
                              "checks": dict(local_ai.checks) if req.get("op") == "swap" else {}}
                    broken = False
                except Exception as e:
                    answer = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                    broken = gpu_broken(e)
                try:
                    answers.write(json.dumps(answer) + "\n")
                    answers.flush()
                except OSError:
                    return 0  # the app has quit (Windows reports a closed pipe as EINVAL)
                if broken:
                    return 0  # CUDA is left unusable in this process; the next request gets a fresh worker
                if local_ai.after_request():
                    return 0  # release PyTorch/CUDA itself; the next request gets a fresh worker
        except Exception as e:
            # Invalid JSON or a lock/IO failure gets the same JSON error response as before.
            answer = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            try:
                answers.write(json.dumps(answer) + "\n")
                answers.flush()
            except OSError:
                return 0
    return 0


def gpu_broken(e: BaseException) -> bool:
    """True for a CUDA failure inside PyTorch, after which this process cannot use the card
    again (an allocator assert, an illegal access); out-of-memory is not one of them."""
    text = str(e)
    if "out of memory" in text.lower():
        return False
    return isinstance(e, RuntimeError) and any(
        k in text for k in ("INTERNAL ASSERT FAILED", "CUDACachingAllocator", "CUDA error", "illegal memory access", "cuDNN error", "CUBLAS_STATUS")
    )


def tune(req: dict, picture, tell) -> dict:
    """Training (tuning.run) on the request's examples; its progress goes out as lines."""
    import base64 as b64

    import tuning

    examples = []
    for ex in req.get("examples") or []:
        examples.append({"image": picture(ex["image"]), "face": picture(ex.get("face")), "target": picture(ex.get("target")),
                         "more": [picture(m) for m in ex.get("more") or []], "person": ex.get("person") or None,
                         "expression": ex.get("expression") or "", "level": ex.get("level") or "", "hair": ex.get("hair") or ""})
    found = tuning.run(str(req.get("mode")), examples, int(req.get("trials") or 20),
                       lambda i, n, best: tell({"trial": i, "of": n, "best": best}))
    for r in found["results"]:
        r["images"] = [b64.b64encode(png).decode("ascii") for png in r["images"]]
    return found


if __name__ == "__main__":
    sys.exit(main())
