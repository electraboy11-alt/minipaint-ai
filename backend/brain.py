"""The brain: a language model (Google Gemini, free tier) that understands a request the
word rules (src/meme-app/router.js) don't, or one with several steps ("kaslı yap, sonra
üstüne yaz"), or one that needs ideas ("komik bir yazı bul"), and plans it as steps of the
app's own tools. The page runs the steps one after another, each on the last result.

Only text goes to Google: the message, the conversation's last messages and a few facts
about the photos (how many, whether a face photo was added). Never a photo, a file path or
the key (that goes in a header, to generativelanguage.googleapis.com only). On the free tier
Google may use what it is sent to improve its products: the settings say so.

The model plans with function calling: each call is a step, checked here against its schema
(an invalid one goes back to the model with what is wrong, so it can fix it), at most
MAX_STEPS calls. ask_user ends the plan with a question and choices for the user; request_feature
ends it with a request for the developer, for what the tools cannot do (the brain writes no code).

Settings, in backend/.env: GEMINI_API_KEY, BRAIN_MODEL (default DEFAULT_MODEL, a Google alias
that follows its newest Flash-Lite model), BRAIN=off to turn it off with a key set. Requests
made today are counted in backend/brain-usage.json (the free tier allows some hundreds a day).
"""

from __future__ import annotations

import datetime
import json
import os
import re
from typing import Any, Callable

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-flash-lite-latest"
MAX_STEPS = 8
MAX_HISTORY = 10
MAX_MESSAGE = 1000
TIMEOUT = 30.0
# Google's keys: "AIza…" (39 characters) and the newer kind with dots in it.
KEY_FORMAT = re.compile(r"^[A-Za-z0-9_.\-]{30,200}$")
MODEL_INFO = "https://generativelanguage.googleapis.com/v1beta/models/{model}"
MODEL_FORMAT = re.compile(r"^[a-z0-9][a-z0-9.\-]{2,60}$")
HERE = os.path.dirname(os.path.abspath(__file__))


class BrainError(Exception):
    """The brain could not answer; `kind` says why: "key" (none, or refused), "limit" (the
    free daily or per-minute limit), "offline" (Google not reached), "answer" (an answer
    that could not be read). The message is Turkish, for the user."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


SYSTEM = """Sen Meme Atölyesi'nin meme yapım asistanısın. Kullanıcı Türkçe konuşur, sen de kısa ve samimi Türkçe yanıt verirsin.
Görevin: isteği anlamak ve uygulamanın araçlarını doğru sırayla çağırmak. Her araç çağrısı bir adımdır; adımlar sırayla, her biri bir öncekinin sonucu üzerinde çalışır.
- Fotoğrafları göremezsin. Sana sadece kaç fotoğraf olduğu ve bir yüz fotoğrafı eklenip eklenmediği söylenir.
- Bir fotoğrafta birden çok kişi varsa kişiyi "who" ile seç: left, middle, right ya da soldan sayarak 1-10. Kullanıcı söylemediyse who verme (en büyük yüz seçilir).
- Görsel tarifleri (description) İngilizce yaz, kısa ve somut olsun: çizim modeli İngilizce anlar.
- Meme yazılarını (caption) Türkçe yaz, kısa ve komik olsun. Yazı değiştirilecekse yeni caption çağır: son yazının yerine geçer (verilmeyen üst ya da alt satır kalır), geri alma gerekmez.
- Komik yazı ya da fikir istenirse ask_user ile 3 kısa seçenek sun; kullanıcı seçince yazıyı caption ile yaz.
- Emin olmadığın bir şey varsa (hangi kişi, hangi yazı) ask_user ile sor.
- Fotoğraf yoksa ve bir görsel isteniyorsa create kullan. Fotoğraf varken create kullanma.
- Yüz değiştirmek (swap) için bir yüz fotoğrafı gerekir; yoksa ve aynı fotoğraftaki kişiler değil de başka biri isteniyorsa önce bunu söyle, uygulama yüz fotoğrafını kullanıcıdan ister.
- Kayıtlı tarifler (adı verilen adım listeleri) sana söylenir; istek birine uyuyorsa recipe ile çalıştır.
- "Önce/sonra", "beklenti/gerçek" gibi iki hâli gösteren memelerde önce değişikliği yap, sonra combine ile ilk fotoğrafla (with=start) yan yana koy ve etiketle.
- Bir istek araçlarla yapılamıyorsa: önce araçları birleştirerek yapmayı dene. Olmuyorsa asla kod yazma ve yapmış gibi davranma: request_feature ile geliştiriciye kısa bir talep yaz ve kullanıcıya, talebi kopyalayıp Claude'a iletebileceğini söyle. Uygulamanın henüz yapamadıkları arasında düşünce balonu, konuşma balonu, hazır meme şablonları (Drake vb.), internette arama ve video var.
- Adımlar bitince kullanıcıya ne yapılacağını tek cümleyle söyle.
İçerik kuralları:
- Gerçek kişilerin yüzleriyle çıplak veya cinsel içerik üretme; göğüs büyütme gibi cinsel vücut değişiklikleri yapma.
- Gerçek bir kişiyi engelliliği, ırkı, dini, cinsel yönelimi gibi özellikleri üzerinden aşağılayan içerik üretme.
- Gerçek kişileri gerçekmiş gibi suç işlerken veya sahte açıklama yaparken gösteren içerik üretme.
Bunlar istenirse kibarca reddet, hiçbir araç çağırma ve başka bir meme fikri öner."""

WHO = {"type": "string", "enum": ["left", "middle", "right", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
       "description": "the person in the photo, from the left; omit for the biggest face"}
LEVEL = {"type": "string", "enum": ["less", "normal", "more"], "description": "how strong the change is"}


def _text(description: str) -> dict[str, Any]:
    return {"type": "string", "description": description}


def _tool(name: str, description: str, properties: dict[str, Any] | None = None, required: list[str] | None = None) -> dict[str, Any]:
    tool: dict[str, Any] = {"name": name, "description": description}
    if properties:
        tool["parameters"] = {"type": "object", "properties": properties, "required": required or []}
    return tool


LOOKS = ["deep_fried", "vhs", "glitch", "newspaper", "old_photo", "pixel_art", "noir", "comic", "mirror"]
EXPRESSIONS = ["laughing", "happy", "shocked", "surprised", "crying", "sad", "sleepy", "angry", "scared",
               "disgusted", "bored", "winking", "smug", "confused"]

TOOLS = [
    _tool("caption", "Classic meme text (white, black outline) at the top and/or bottom of the photo.",
          {"top": _text("Turkish text at the top, may be empty"), "bottom": _text("Turkish text at the bottom, may be empty")}),
    _tool("background", "Replace the background; the person stays.", {"description": _text("the new background, in English")}, ["description"]),
    _tool("clothes", "Change the clothes of a person; face and background stay.",
          {"description": _text("the new clothes, in English"), "who": WHO}, ["description"]),
    _tool("hair", "Change the hair of a person; the face stays.",
          {"description": _text("the new hair, in English"), "who": WHO, "level": LEVEL}, ["description"]),
    _tool("expression", "Give a person's face another expression; the person stays recognisable.",
          {"expression": {"type": "string", "enum": EXPRESSIONS}, "who": WHO, "level": LEVEL}, ["expression"]),
    _tool("face", "Add something to a face or change its look a little (glasses, beard, makeup, older, younger); identity kept.",
          {"description": _text("what changes on the face, in English"), "who": WHO, "level": LEVEL}, ["description"]),
    _tool("body", "Make a person's body muscular, fit or slim; face and clothes stay.",
          {"style": {"type": "string", "enum": ["muscular", "fit", "slim"]}, "who": WHO, "level": LEVEL}, ["style"]),
    _tool("swap", "Put another face on a person. mode swap: the person becomes the face photo's person, redrawn to fit; "
          "paste: the face put on as it is; head: the whole head with its hair. With both, two people in the photo trade faces; "
          "with from_who, that person's face in this photo goes on to_who.",
          {"mode": {"type": "string", "enum": ["swap", "paste", "head"]}, "everyone": {"type": "boolean"},
           "both": {"type": "boolean"}, "from_who": WHO, "to_who": WHO}),
    _tool("sharpen", "Make the whole photo sharper and more detailed."),
    _tool("fix", "Lightly retouch a body: straighten crooked or melted parts."),
    _tool("edit", "Change the whole picture by an instruction (season, style, light), when no other tool fits.",
          {"description": _text("the change, in English")}, ["description"]),
    _tool("create", "Create a new image from a description (only when there is no photo).",
          {"description": _text("the image, in English")}, ["description"]),
    _tool("effect", "A fixed look for the whole picture: deep_fried (the burnt deep fried meme), vhs (old video tape), "
          "glitch (broken digital picture), newspaper (old newspaper print), old_photo (faded sepia photo), pixel_art, "
          "noir (dramatic black and white), comic (comic book drawing), mirror (flipped left to right).",
          {"look": {"type": "string", "enum": LOOKS}, "level": LEVEL}, ["look"]),
    _tool("combine", "Put two pictures together: the current one and an earlier one (with: start = the photo before this "
          "plan's first step, previous = the photo before the last step), side by side or stacked, with an optional label "
          "on each (Turkish, written in capitals at its top). first: which comes first (left or top).",
          {"kind": {"type": "string", "enum": ["side_by_side", "stack"]}, "with": {"type": "string", "enum": ["start", "previous"]},
           "first": {"type": "string", "enum": ["with", "current"]}, "labels": {"type": "array", "items": {"type": "string"}}},
          ["kind", "with"]),
    _tool("border", "A frame round the picture.", {"size": {"type": "string", "enum": [str(n) for n in range(1, 11)]},
                                                   "colour": {"type": "string", "enum": ["white", "black"]}}),
    _tool("ratio", "Give the picture an Instagram shape (1:1 post, 4:5 post, 9:16 story or reels, 16:9); nothing is cut "
          "off, the space round it is filled with a blurred copy.", {"ratio": {"type": "string", "enum": ["1:1", "4:5", "9:16", "16:9"]}},
          ["ratio"]),
    _tool("recipe", "Run one of the user's saved recipes (named steps) by its name.", {"name": _text("the recipe's name")}, ["name"]),
    _tool("request_feature", "When the app's tools can't do what is asked, even combined: write a short request for the "
          "app's developer (Claude Code) to build it. Ends the plan. Never write code yourself.",
          {"title": _text("a short name for the missing tool, in Turkish"), "wanted": _text("what it should do, in Turkish"),
           "why": _text("why the current tools can't do it, in Turkish")}, ["title", "wanted"]),
    _tool("undo", "Take the last change back."),
    _tool("ask_user", "Ask the user a question, with up to 4 short choices to click. Ends the plan.",
          {"question": _text("the question, in Turkish"), "options": {"type": "array", "items": {"type": "string"}}}, ["question"]),
]
SPECS = {t["name"]: t.get("parameters", {"type": "object", "properties": {}, "required": []}) for t in TOOLS}


def check(name: str, args: Any) -> tuple[dict[str, Any] | None, str]:
    """(the step, "") when `name` and `args` fit a tool, else (None, what is wrong, for the
    model). Unknown arguments are dropped; "normal" level becomes ""."""
    spec = SPECS.get(name)
    if spec is None:
        return None, f"unknown tool {name!r}; use one of {sorted(SPECS)}"
    if not isinstance(args, dict):
        args = {}
    step: dict[str, Any] = {"tool": name}
    for key, rule in spec["properties"].items():
        if key not in args or args[key] is None:
            continue
        value = args[key]
        kind = rule["type"]
        if kind == "string":
            if not isinstance(value, (str, int)) or isinstance(value, bool):
                return None, f"{key} must be a string"
            value = str(value).strip()[:300]
            if "enum" in rule and value not in rule["enum"]:
                return None, f"{key} must be one of {rule['enum']}"
        elif kind == "boolean":
            if not isinstance(value, bool):
                return None, f"{key} must be true or false"
        elif kind == "array":
            if not isinstance(value, list):
                return None, f"{key} must be a list"
            value = [str(v).strip()[:80] for v in value if str(v).strip()][:4]
        step[key] = value
    for key in spec["required"]:
        if not step.get(key):
            return None, f"{key} is required"
    if step.get("level") == "normal":
        step["level"] = ""
    if name == "caption" and not (step.get("top") or step.get("bottom")):
        return None, "give top or bottom text"
    return step, ""


def _read(path: str) -> str:
    """backend/.env as text: UTF-8 (with or without a BOM), or the Windows Turkish code page
    when an editor saved it so (python-dotenv alone would fail on it)."""
    with open(path, "rb") as f:
        raw = f.read()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1254", errors="replace")


def _env(path: str) -> dict[str, str]:
    import io

    from dotenv import dotenv_values

    values = {k: v for k, v in os.environ.items() if k in ("GEMINI_API_KEY", "BRAIN_MODEL", "BRAIN")}
    if path and os.path.isfile(path):
        for k, v in dotenv_values(stream=io.StringIO(_read(path))).items():
            if k in ("GEMINI_API_KEY", "BRAIN_MODEL", "BRAIN") and v is not None:
                values[k] = v
    return values


def settings(env_path: str) -> dict[str, Any]:
    """What the page may know: whether a key is saved (never the key), the model, whether
    the brain is on, and today's request count."""
    env = _env(env_path)
    key = bool((env.get("GEMINI_API_KEY") or "").strip())
    off = (env.get("BRAIN") or "").strip().lower() == "off"
    return {"configured": key, "enabled": key and not off, "model": (env.get("BRAIN_MODEL") or "").strip() or DEFAULT_MODEL,
            "today": usage(env_path)}


def save(env_path: str, key: str | None = None, model: str | None = None, enabled: bool | None = None) -> None:
    """Puts the key, the model and on/off in backend/.env (each only when given). An empty
    model goes back to the default; an empty key removes the key."""
    changes: dict[str, str | None] = {}
    if key is not None:
        key = key.strip()
        key = key.strip("\"'` ")
        if "…" in key or key.startswith("..."):
            raise ValueError("bu, listede görünen kısaltılmış anahtar (…ile başlıyor); AI Studio'da anahtarın adına ya da yanındaki kopyala simgesine bas, tam anahtarı kopyala")
        if key and not KEY_FORMAT.match(key):
            raise ValueError("bu bir Gemini anahtarına benzemiyor (Google AI Studio'daki “API key”, genelde AIza ile başlar)")
        changes["GEMINI_API_KEY"] = key or None
    if model is not None:
        model = model.strip()
        if model and not MODEL_FORMAT.match(model):
            raise ValueError("model adı geçersiz (ör. gemini-flash-lite-latest)")
        changes["BRAIN_MODEL"] = model or None
    if enabled is not None:
        changes["BRAIN"] = None if enabled else "off"
    try:
        text = _read(env_path)
    except OSError:
        text = ""
    lines = [ln for ln in text.splitlines() if ln.split("=", 1)[0].strip() not in changes]
    lines += [f"{k}={v}" for k, v in changes.items() if v]
    with open(env_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    for k, v in changes.items():
        if v:
            os.environ[k] = v
        else:
            os.environ.pop(k, None)


def _usage_path(env_path: str) -> str:
    return os.path.join(os.path.dirname(env_path) or HERE, "brain-usage.json")


def usage(env_path: str) -> int:
    """Requests sent to Google today (this computer's day)."""
    try:
        with open(_usage_path(env_path), encoding="utf-8") as f:
            saved = json.load(f)
        return int(saved.get("count", 0)) if saved.get("date") == datetime.date.today().isoformat() else 0
    except (OSError, ValueError, AttributeError):
        return 0


def _count(env_path: str) -> None:
    saved = {"date": datetime.date.today().isoformat(), "count": usage(env_path) + 1}
    try:
        with open(_usage_path(env_path), "w", encoding="utf-8") as f:
            json.dump(saved, f)
    except OSError:
        pass  # a count not saved is no reason to fail the request


def _http(method: str, url: str, headers: dict[str, str], body: dict[str, Any] | None = None) -> tuple[int, Any]:
    """One request with the standard library (nothing else to install); (status, parsed JSON
    answer or None). Raises BrainError("offline") when Google is not reached."""
    import urllib.error
    import urllib.request

    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:  # Google answered with an error: its status and words
        status, raw = e.code, e.read()
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise BrainError("offline", f"Google'a ulaşılamadı ({type(e).__name__}); internet bağlantını kontrol et") from e
    try:
        return status, json.loads(raw.decode("utf-8"))
    except ValueError:
        return status, None


def default_get(url: str, headers: dict[str, str]) -> tuple[int, Any]:
    """GETs JSON; (status, parsed answer or None). Raises BrainError("offline")."""
    return _http("GET", url, headers)


def test(env_path: str, get: Callable[[str, dict[str, str]], tuple[int, Any]] = default_get) -> dict[str, Any]:
    """Whether the saved key and model work: one small request for the model's details (no
    message, no picture, not counted as a plan). {"ok": bool, "message": text for the user}."""
    env = _env(env_path)
    key = (env.get("GEMINI_API_KEY") or "").strip()
    if not key:
        return {"ok": False, "message": "Anahtar kayıtlı değil."}
    model = (env.get("BRAIN_MODEL") or "").strip() or DEFAULT_MODEL
    try:
        status, answer = get(MODEL_INFO.format(model=model), {"x-goog-api-key": key})
    except BrainError as e:
        return {"ok": False, "message": str(e)}
    if status == 200:
        return {"ok": True, "message": f"Anahtar çalışıyor ({model})."}
    return {"ok": False, "message": str(_error(status, answer))}


def default_post(url: str, headers: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
    """POSTs JSON; (status, parsed answer or None). Raises BrainError("offline") when Google
    is not reached."""
    return _http("POST", url, headers, body)


def _facts(context: dict[str, Any]) -> str:
    photos = int(context.get("photos") or 0)
    parts = [f"Fotoğraf sayısı: {photos}." if photos else "Fotoğraf yok."]
    if photos:
        parts.append("Düzenlenen fotoğraf: " + (f"{int(context['current'])}. fotoğraf." if context.get("current") else "son sonuç."))
    parts.append("Yüz fotoğrafı eklendi." if context.get("face_photo") else "Yüz fotoğrafı eklenmedi.")
    names = [str(n)[:60] for n in (context.get("recipes") or []) if str(n).strip()][:50]
    parts.append("Kayıtlı tarifler: " + ", ".join(names) + "." if names else "Kayıtlı tarif yok.")
    return " ".join(parts)


def _contents(message: str, history: list[dict[str, Any]], context: dict[str, Any]) -> list[dict[str, Any]]:
    contents = []
    for turn in history[-MAX_HISTORY:]:
        text = str(turn.get("text", ""))[:MAX_MESSAGE].strip()
        if text:
            contents.append({"role": "model" if turn.get("role") == "model" else "user", "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": f"[{_facts(context)}]\n{message[:MAX_MESSAGE]}"}]})
    return contents


def _error(status: int, answer: Any) -> BrainError:
    detail = ""
    if isinstance(answer, dict) and isinstance(answer.get("error"), dict):
        detail = str(answer["error"].get("message", ""))[:200]
    if status == 429:
        return BrainError("limit", "Günlük ücretsiz beyin limiti doldu (ya da dakikada çok istek gitti); basit komutlar çalışmaya devam ediyor")
    if status in (401, 403) or (status == 400 and "API key" in detail):
        return BrainError("key", "Gemini anahtarı çalışmadı; Beyin ayarlarından yeni bir anahtar gir")
    if status == 404:
        return BrainError("answer", "Gemini modeli bulunamadı; Beyin ayarlarındaki model adını kontrol et (ör. " + DEFAULT_MODEL + ")")
    return BrainError("answer", f"Gemini hata verdi (HTTP {status}{': ' + detail if detail else ''})")


def plan(message: str, context: dict[str, Any] | None = None, history: list[dict[str, Any]] | None = None,
         env_path: str = "", post: Callable[[str, dict[str, str], dict[str, Any]], tuple[int, Any]] = default_post) -> dict[str, Any]:
    """{"reply": text for the user, "steps": [{"tool", ...args}], "question": {"text",
    "options"} or None, "request": {"title", "wanted", "why"} or None (a tool the app lacks,
    for its developer)} for `message`. Raises BrainError."""
    env = _env(env_path)
    key = (env.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise BrainError("key", "Beyin için bir Gemini anahtarı gerekiyor; üstteki Beyin düğmesinden ekleyebilirsin")
    if (env.get("BRAIN") or "").strip().lower() == "off":
        raise BrainError("key", "Beyin kapalı; üstteki Beyin düğmesinden açabilirsin")
    model = (env.get("BRAIN_MODEL") or "").strip() or DEFAULT_MODEL
    url = API.format(model=model)
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    contents = _contents(message.strip(), history or [], context or {})
    steps: list[dict[str, Any]] = []
    question = None
    request = None
    reply = ""
    calls = 0
    while True:
        body = {"systemInstruction": {"parts": [{"text": SYSTEM}]}, "contents": contents,
                "tools": [{"functionDeclarations": TOOLS}], "generationConfig": {"temperature": 0.7}}
        status, answer = post(url, headers, body)
        _count(env_path)
        if status != 200:
            raise _error(status, answer)
        try:
            candidate = answer["candidates"][0]
            content = candidate.get("content") or {}
            parts = content.get("parts") or []
        except (KeyError, IndexError, TypeError):
            if isinstance(answer, dict) and (answer.get("promptFeedback") or {}).get("blockReason"):
                return {"reply": "Bu isteği yapamıyorum. Başka bir meme fikri dener misin?", "steps": [], "question": None, "request": None}
            raise BrainError("answer", "Gemini'nin cevabı okunamadı") from None
        said = " ".join(p["text"].strip() for p in parts if isinstance(p.get("text"), str) and not p.get("thought")).strip()
        if said:
            reply = said
        wanted = [p["functionCall"] for p in parts if isinstance(p.get("functionCall"), dict)]
        if not wanted:
            if not parts and candidate.get("finishReason") not in (None, "STOP"):
                reply = reply or "Bu isteği yapamıyorum. Başka bir meme fikri dener misin?"
            break
        # The model's turn goes back as it came (with any thought signatures in it).
        contents.append({"role": "model", "parts": parts})
        answers = []
        stop = False
        for call in wanted:
            name = str(call.get("name", ""))
            calls += 1
            if calls > MAX_STEPS:
                stop = True
                answers.append({"functionResponse": {"name": name, "response": {"error": "too many steps; stop"}}})
                continue
            step, wrong = check(name, call.get("args"))
            if step is None:
                answers.append({"functionResponse": {"name": name, "response": {"error": wrong}}})
            elif name == "ask_user":
                question = {"text": step["question"], "options": step.get("options", [])}
                stop = True
                answers.append({"functionResponse": {"name": name, "response": {"ok": True}}})
            elif name == "request_feature":
                request = {"title": step["title"], "wanted": step["wanted"], "why": step.get("why", "")}
                stop = True
                answers.append({"functionResponse": {"name": name, "response": {"ok": True}}})
            else:
                steps.append(step)
                answers.append({"functionResponse": {"name": name, "response": {
                    "ok": True, "step": len(steps), "note": "planned; it runs on the result of the previous step"}}})
        if stop:
            if calls > MAX_STEPS and not (question or request):
                reply = reply or f"İstek çok adımlı; ilk {MAX_STEPS} adımı yapıyorum."
            break
        contents.append({"role": "user", "parts": answers})
    return {"reply": reply, "steps": steps, "question": question, "request": request}
