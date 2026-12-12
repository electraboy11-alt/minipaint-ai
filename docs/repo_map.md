# Proje haritası

Kod tabanını taramadan önce buraya bak. Uzun dosyalarda (faceswap.py, local_ai.py, meme.js) tümünü okuma: fonksiyonu ara, yalnız o aralığı oku.
Ayrıntılı davranış README.md'de, her modülün en üstündeki açıklamada.

## Uygulama
| Dosya | Satır | Ne yapar |
|---|---|---|
| `meme.html` | | Sayfanın kendisi: sohbet kutusu, ayarlar, Eğitim penceresi |
| `src/meme-app/meme.js` | ~3000 | Sayfanın bütün davranışı: mesaj gönderme, fotoğraf tepsisi, araçlar, Eğitim modu, Güncelle |
| `src/meme-app/meme.css` | | Görünüş (renkler `:root` değişkenlerinde) |
| `src/meme-app/router.js` | ~500 | Türkçe isteği okuyup araç seçer (swap, body, hair, caption, erase...); yazım hatalarına dayanıklı |
| `src/meme-app/pack.js` | ~90 | Eğitim modunun test paketi (.zip) okuyucusu |
| `src/meme-app/cage/` | | Beynin yazdığı Python'un çalıştığı tarayıcı kafesi (Pyodide) |

## Backend (`backend/`, düz dosyalar)
| Dosya | Satır | Ne yapar |
|---|---|---|
| `app.py` | ~1050 | FastAPI uçları (`/api/...`); yeni POST uçları `check_own_origin` kullanır |
| `local_ai.py` | ~2000 | Yerel modellerle resim yapma/düzenleme; yüz değiştirmenin yeniden çizim adımları |
| `faceswap.py` | ~1700 | Yüz değiştirme: inswapper, kafa alanı, çene rehberi, yumuşatma, ton, iki benzerlik hakemi (ArcFace, SFace) ve ortak ölçek |
| `faces.py` | ~170 | Yüz ve kişi bulma |
| `tuning.py` | ~380 | Eğitim modu: ayar arama, puanlama |
| `local_client.py` / `local_worker.py` | | Modellerin ayrı süreçte çalışması |
| `brain.py` | ~600 | Beyin (dil modeli): yalnız metin alır, araç seçer |
| `cage.py` | ~180 | Beynin Python'unu yalnız `ast.parse` ile denetler; host'ta asla çalıştırmaz |
| `drawops.py` | ~670 | Beynin kendine yaptığı çizim araçları |
| `effects.py` | ~320 | Modelsiz sabit efektler |
| `erase.py` | ~180 | LaMa ile silme |
| `meaning.py` | ~140 | Kurallarla anlaşılmayan isteği anlamına göre eşleme |
| `recipes.py`, `exam.py` | | Tarifler; beynin sınavı |
| `upscale.py` | ~110 | Büyütme (süper çözünürlük) |
| `updater.py` | ~230 | Güncelle: `claude/python-backend` dalını indirir; kullanıcının ayar dosyalarını korur |
| `launch.py`, `setup_local_ai.py` | | Açılış ve yerel yapay zekâ kurulumu |

## Testler
- `npm test`: `src/meme-app/router.test.mjs`, `src/meme-app/pack.test.mjs`
- `backend/test_<modül>.py` (pytest)

## Dokunulmayacaklar
`backend/.env` ve `backend/*.json` ayar dosyaları, `backend/models/`, kişilerin fotoğrafları (bkz. `.clinerules`, `.clineignore`).
