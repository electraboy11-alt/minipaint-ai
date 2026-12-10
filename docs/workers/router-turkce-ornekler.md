# Rapor: router-turkce-ornekler

- Dal: `cline/router-turkce-ornekler`
- Model: Cline

## Ne yapıldı

`src/meme-app/router.test.mjs` dosyasına yeni bir `test(...)` bloğu eklendi. Blokta 36 örnek var; her biri `route('<istek>').tool` için beklenen aracı denetler.

Kapsanan istek türleri:
- farklı yazımlar: Türkçe karaktersiz (`sagdakini kasli yap`), harf hatalı (`yüznü`, `sağdakne`), slang (`knk`, `pls`), `yapsana`, `yapar mısın`, emojili (`😀mutlu olsun`)
- araçlar: `swap`, `body`, `hair`, `clothes`, `background`, `caption`, `erase`, `expression`, `undo`, `repeat`, `sharpen`
- gerçek kişi adı kullanılmadı

`router.js` dosyasına dokunulmadı, yalnız `router.test.mjs` değiştirildi.

## Değişen dosyalar

- `src/meme-app/router.test.mjs` (yeni test bloğu eklendi)

## Testler

| Komut | Sonuç (geçti / kaldı / çalıştırılmadı) |
|---|---|
| `node --test src/meme-app/router.test.mjs src/meme-app/pack.test.mjs` | geçti (20/20, fail 0) |

Hiçbir örnek başarısız olmadı, dolayısıyla `todo` bloğuna taşınması gereken örnek yok.

## Takıldığım yer / başkana sorular

Yok.

## Bulduğum ama düzeltmediğim şeyler

Yok.
