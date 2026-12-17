"""THIRD_PARTY.md lists every model and package the code names: one added without its licence
written down fails here."""

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _listed() -> str:
    with open(os.path.join(ROOT, "THIRD_PARTY.md"), encoding="utf-8") as f:
        return f.read()


def _source(name: str) -> str:
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read()


def test_every_model_the_code_downloads_has_its_licence_listed():
    listed = _listed()
    modules = [n for n in os.listdir(HERE) if n.endswith(".py") and not n.startswith(("test_", "conftest"))]
    files = {m for n in modules for m in re.findall(r"[A-Za-z0-9_.-]+\.(?:onnx|pth)\b", _source(n))}
    files |= set(re.findall(r"[A-Za-z0-9_.-]+_sd15\.bin\b", _source("local_ai.py")))
    repos = {r for n in ("local_ai.py", "meaning.py", "disk.py")
             for r in re.findall(r'"([A-Za-z][A-Za-z0-9_-]*/[A-Za-z0-9_.-]+)"', _source(n))}
    assert len(files) >= 10 and len(repos) >= 10  # the search still finds them
    missing = sorted(x for x in files | repos if x not in listed)
    assert not missing, f"THIRD_PARTY.md'ye lisansıyla yaz: {missing}"


def test_every_package_the_app_installs_has_its_licence_listed():
    listed = _listed()
    names = set()
    for req in ("requirements.txt", "requirements-local.txt", "requirements-dev.txt"):
        for line in _source(req).splitlines():
            line = line.strip()
            if line and not line.startswith(("#", "-r")):
                names.add(re.split(r"[\[<>=~! ]", line)[0])
    with open(os.path.join(ROOT, "package.json"), encoding="utf-8") as f:
        names |= set(json.load(f).get("dependencies", {}))
    missing = sorted(n for n in names if f"| {n} " not in listed and f"| {n} (" not in listed)
    assert not missing, f"THIRD_PARTY.md'ye lisansıyla yaz: {missing}"
