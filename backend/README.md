# Yapay zekâ backend'i (Python)

Tarayıcıdaki editör ile bu bilgisayarda çalışan görsel modelleri arasında duran küçük sunucu.
Fotoğraflar ve onlardan yapılan hiçbir şey dış bir servise gönderilmez. Anahtarlar (`GEMINI_API_KEY`,
`UPDATE_TOKEN`) yalnızca burada, `backend/.env` içinde durur; tarayıcıya hiç gönderilmez.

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

`/api/generate` ve `/api/edit` bu bilgisayarda çalışır; ücret yoktur.

## Testler (ücretsiz, ağ kullanmaz)

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Basit sohbet ekranı: `meme.html`

Editörle aynı sunucuda açılır: <http://localhost:8080/meme.html>

- Kutuya ne istediğini yaz, Enter'a bas. Fotoğraf yoksa yapay zekâ yeni bir görsel üretir.
- **+** ile fotoğraf ekle (ya da yapıştır): yazdığın şeye göre yapay zekâ fotoğrafı düzenler.
- Her sonuç bir sonraki mesajın fotoğrafı olur; adım adım düzeltebilirsin. Fotoğraf kartındaki × baştan başlatır.
- **Aa** düğmesi meme yazısı modunu açar: `Üst yazı | Alt yazı` yaz. Bu kısım tarayıcıda çizilir, yapay zekâ
  ve ücret gerektirmez. Büyük harfler tarayıcının diline göre yapılır (Türkçe'de i → İ).
- Her sonucun altında **İndir** düğmesi var.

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
- **Meme Caption…**: üst ve alt yazıyı klasik meme biçiminde ekler (beyaz, siyah kenarlı, büyük harf,
  ortalı, resme sığacak en büyük boyutta). Yapay zekâ ve backend gerektirmez. İki ayrı yazı katmanı
  oluşur; Text aracıyla sonradan düzenlenebilir, tek Geri Al ikisini birden kaldırır. Varsayılan font
  Impact'tir (Windows ve macOS'ta yüklü gelir; yoksa tarayıcı başka bir fonta düşer).
- **AI Settings…**: backend adresi (varsayılan `http://localhost:8787`). Adresi değiştirirsen
  `backend/.env` içindeki `ALLOWED_ORIGINS`'e editörün adresini ekle.

Meme için: resmi aç (ya da **Generate Image…** ile üret), istersen **Edit Selection with AI…** ile
düzenle, sonra **Meme Caption…** ile yazıyı ekle.
