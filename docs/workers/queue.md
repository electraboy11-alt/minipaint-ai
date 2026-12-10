# İşçi görev kuyruğu

Başkan (Claude Code) görevleri buraya yazar; işçi (Cline) yalnız "bekliyor" durumundaki bir görevi alır.
Durumlar: bekliyor → çalışılıyor → teslim edildi → birleştirildi / düzeltme istendi.
"çalışılıyor" işaretli görevin dosyalarına başkan dokunmaz.

---

## router-turkce-ornekler
- **Durum:** teslim edildi
- **Dal:** `cline/router-turkce-ornekler`
- **Dokunulacak dosya:** yalnız `src/meme-app/router.test.mjs` (router.js'e DOKUNMA)
- **İş:** Yönlendiricinin günlük, argo, kısaltmalı ve yazım hatalı Türkçe isteklerle doğru aracı seçtiğini deneyen yeni bir `test(...)` bloğu ekle. 30-40 örnek; her biri `route('<istek>').tool` için beklenen araç:
  - farklı yazımlar: Türkçe karaktersiz ("sagdakini kasli yap"), harf hatalı, "knk", "pls", "yapsana", "yapar mısın", emojili
  - araçlar: `swap`, `body`, `hair`, `clothes`, `background`, `caption`, `erase`, `expression`, `undo`, `repeat`, `sharpen`
  - gerçek kişi adı kullanma
- **Kabul kriteri:**
  1. `npm test` çalıştırıldı.
  2. Geçmeyen örnekler SİLİNMEZ ve beklenen değerleri değiştirilmez: hepsini ayrı bir `test('... (henüz anlaşılmıyor)', { todo: true }, () => { ... })` bloğuna taşı (todo testi kırmızı olsa da `npm test`'i düşürmez) ve raporda tek tek listele: istek, beklenen araç, gelen araç. Başkan bunlara bakıp router.js'i düzeltecek.
  3. Geçen örnekler normal `test(...)` bloğunda kalır; `npm test` yeşil biter.
  4. Rapor: `docs/workers/router-turkce-ornekler.md`.
- **Neden:** Kullanıcı isteklerini yazdığı gibi anlamak; yanlış anlaşılan ifadeleri bulmak.
