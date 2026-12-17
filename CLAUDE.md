# Meme Atölyesi: Claude Code için kurallar

Kullanıcıyla Türkçe konuş. Bu dosya her oturumda okunur; işçi ajanların (Cline, OpenCode) kuralları
`AGENTS.md` ve `.clinerules` içinde, proje haritası `docs/repo_map.md`.

## Dallar ve güncelleme
- Uygulamanın **Güncelle** düğmesi `claude/python-backend` dalını indirir (`backend/updater.py`). Bu dala
  gönderilen her şey kullanıcının uygulamasına gider: yalnızca testleri geçen işi gönder.
- Güncelle dosyaların üstüne yazar, silmez; `backend/.env` ve `updater.KEEP_FILES` içindekiler korunur.
- İşçi dalları (`cline/*`, `opencode/*`) incelenmeden birleştirilmez.

## Yasaklar
- `backend/.env` dosyasını okuma, yazdırma, düzenleme (API anahtarları, `UPDATE_TOKEN`). Anahtarlar sayfaya
  ve loglara asla gitmez. `.gitignore`'daki ayar/sonuç dosyalarını (`.local-ai.json`, `tools.json`,
  `tuned.json`, `tune-results.json`, `brain-usage.json`, `recipes.json`) commit etme.
- Kullanıcının onayı olmadan ağır iş başlatma: `setup_local_ai.py`, `warm_up()`, `tuning.run()`,
  `exam.run()`, `meaning.py --check`, gerçek modelle resim üretimi, benchmark. Testleri paralel çalıştırma
  (8 GB RAM, GTX 1650 4 GB; iki model aynı anda yüklenince bilgisayar donuyor).
- Beynin yazdığı Python bilgisayarda asla çalışmaz (yalnız tarayıcı kafesinde, Pyodide); backend onu
  yalnızca `ast.parse` eder.
- Kullanıcının ve arkadaşlarının fotoğraflarını commit etme; gerçek kişi adı kullanma.
- Yeni bağımlılık ya da modelin lisansını önce kontrol et. Yüz modelleri (InsightFace, FaceID, BiSeNet)
  yalnız ticari olmayan kullanım; XSeg GPL-3.0. Eklenmeyecekler: FaceFusion, Forge Neo, Ultralytics,
  Ollama, zemberek, LivePortrait, CodeFormer, SDXL/FLUX ve 8B üstü dil modelleri.
- Yeni POST uç noktaları `check_own_origin` kullanır.

## Testler (hiçbiri model yüklemez)
- JavaScript: `npm test`
- Python: `cd backend` sonra `python -m pytest -q` (Windows: `.venv\Scripts\python -m pytest -q`)
- Düzenlemeden sonra `.claude/hooks/quick-check.mjs` kendiliğinden hızlı denetim yapar: `src/meme-app`
  altındaki JS için `npm test`, `backend/*.py` için sözdizimi.
- `.claude/hooks/guard.mjs` her araç çağrısından önce bakar: `backend/.env`'e dokunan okuma, düzenleme ya da
  komut reddedilir; kurulum, eğitim, sınav ve paralel test komutları kullanıcıya sorulur.
- Gerçek modelle denenmemiş bir şey için "çözüldü" ya da kesin hız iddiası yazma.

## Commit
- Mesajlar İngilizce, kısa başlık + neden. Kullanıcıya her değişiklikten sonra Güncelle'ye basmasını söyle.

## Görsel kurallar
Tüm arayüz işleri @DESIGN.md dosyasına uyar.
