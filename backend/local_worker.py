"""The local image models in a process of their own (started by local_client.py).

A crash inside native code (the graphics driver, running out of memory) ends this process
only; the app reports it and starts a new one. One request per line on stdin, one answer
per line on stdout, both JSON:

    {"op": "generate", "prompt": "...", "size": "1024x1024"}
    {"op": "edit", "prompt": "...", "image": "<base64 PNG>", "mask": "<base64 PNG>" | null}
    -> {"ok": true, "image": "<base64 PNG>"} | {"ok": false, "error": "..."}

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

    def picture(data: str | None) -> Image.Image | None:
        return None if data is None else Image.open(io.BytesIO(base64.b64decode(data)))

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            if req.get("op") == "generate":
                png = local_ai.generate(req["prompt"], req.get("size", "auto"))
            elif req.get("op") == "edit":
                png = local_ai.edit(req["prompt"], picture(req["image"]), picture(req.get("mask")))
            else:
                raise ValueError(f"unknown op {req.get('op')!r}")
            answer = {"ok": True, "image": base64.b64encode(png).decode("ascii")}
        except Exception as e:
            answer = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        answers.write(json.dumps(answer) + "\n")
        answers.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
