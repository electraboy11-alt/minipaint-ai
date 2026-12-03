# Yapay zekâ backend'i (Python)

Tarayıcıdaki editör ile OpenAI Images API arasında duran küçük sunucu.
`OPENAI_API_KEY` yalnızca burada, `backend/.env` içinde durur; tarayıcıya hiç gönderilmez.

## Kurulum

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # sonra .env içine anahtarını yaz
uvicorn app:app --port 8787
```

Kontrol: <http://localhost:8787/api/health> → `key_configured: true` görmelisin.

## Uç noktalar

| Yol | Girdi | Çıktı |
|---|---|---|
| `GET /api/health` | – | anahtar var mı, hangi model |
| `POST /api/generate` | JSON `{"prompt": "...", "size": "auto"}` | `{"image": "<base64 PNG>"}` |
| `POST /api/edit` | form: `image` (PNG), `mask` (PNG, isteğe bağlı), `prompt`, `size` | `{"image": "<base64 PNG>"}` |

`size`: `auto`, `1024x1024`, `1536x1024`, `1024x1536`.

Maske görselle aynı boyutta, alfa kanallı bir PNG olmalı; **tamamen şeffaf (alfa = 0) alanlar düzenlenir**.
Model maskeyi sadece yön gösterici olarak kullanır, dışını da değiştirebilir: editör sonucu yeni katman
olarak eklemeli ve maske dışındaki pikselleri orijinalden geri yüklemeli.

Her `/api/generate` ve `/api/edit` çağrısı OpenAI hesabından ücret düşer.

## Testler (ücretsiz, ağ kullanmaz)

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```
