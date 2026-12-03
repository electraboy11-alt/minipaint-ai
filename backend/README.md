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

## Editörde kullanım

İki terminal aç:

```bash
cd backend && source .venv/bin/activate && uvicorn app:app --port 8787
```

```bash
npm install && npm run server     # editör http://localhost:8080 adresinde açılır
```

Menü çubuğundaki **AI** menüsü:

- **Generate Image…**: yazdığın açıklamadan resim üretir, yeni katman olarak tuvale sığdırır.
- **Edit Selection with AI…**: önce Seçim aracıyla (Selection) bir alan seç. Görünen resim ve seçimden
  üretilen maske backend'e gider. Sonuç yeni katman olarak eklenir ve bu katman **yalnızca seçim içindeki
  pikselleri** içerir; seçim dışında orijinal resim değişmeden görünür.
- **AI Settings…**: backend adresi (varsayılan `http://localhost:8787`). Adresi değiştirirsen
  `backend/.env` içindeki `ALLOWED_ORIGINS`'e editörün adresini ekle.

Meme için: resmi aç, **Generate Image…** ya da **Edit Selection with AI…** ile görseli hazırla,
sonra Text aracıyla yazıyı ekle.
