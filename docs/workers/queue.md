# İşçi görev kuyruğu

Başkan (Claude Code) görevleri buraya yazar; işçi (Cline ya da OpenCode) yalnız "bekliyor" durumundaki bir görevi alır.
Durumlar: bekliyor → çalışılıyor → teslim edildi → birleştirildi / düzeltme istendi.
"çalışılıyor" işaretli görevin dosyalarına başkan dokunmaz.

---

## router-turkce-ornekler
- **Durum:** düzeltme istendi (yerine `router-turkce-ornekler-2`)
- **Başkanın notu:** Testler geçiyor ama ölçtükleri az. 36 örneğin çoğu düzgün Türkçe ve birkaçı router.js'teki açıklama satırlarından ya da var olan testlerden kopya ("arka planı uzay yap", "vhs yap", "takım elbise giydir"). Sadece iki örnekte Türkçe karakter yok ya da yazım hatası var; "knk", "pls", "yapsana" tek başına istek değil. Bu yüzden birleştirilmedi.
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

## router-turkce-ornekler-2
- **Durum:** bekliyor
- **Dal:** `opencode/router-turkce-ornekler-2` (Cline yaparsa `cline/router-turkce-ornekler-2`)
- **Dokunulacak dosya:** yalnız `src/meme-app/router.test.mjs` (router.js'e DOKUNMA)
- **İş:** İlk görevin aynısı, şu kurallarla. 30-40 yeni örnek:
  1. Her örnek gerçek bir istek olsun ve en az iki şeyi birden taşısın: Türkçe karaktersiz yazım, harf hatası, argo/kısaltma ("knk", "pls", "bi", "şunu", "yapsana", "yapar mısın", "olsun"), emoji. Örnek: "arkayi bulanik yap knk", "sacini sari yapsana", "bi daha yap pls".
  2. Tek kelimelik ya da anlamsız istek yok ("knk", "pls" tek başına olmaz).
  3. `router.js` açıklamalarındaki ve `router.test.mjs`'te zaten olan cümleleri kopyalama; `grep` ile kontrol et.
  4. Her araçtan en az 2 örnek: `swap`, `body`, `hair`, `clothes`, `background`, `caption`, `erase`, `expression`, `undo`, `repeat`, `sharpen`, `face`, `effect`.
  5. Beklenen aracı bir kullanıcının kastına göre yaz, yönlendiricinin cevabına bakarak değil. Örneği önce yaz, sonra çalıştır.
- **Kabul kriteri:** ilk görevle aynı (geçmeyenler `{ todo: true }` bloğuna, silinmez; `npm test` yeşil; rapor `docs/workers/router-turkce-ornekler-2.md`, geçmeyenleri tek tek listele). En az birkaç geçmeyen örnek çıkması normal ve istenen bir sonuç.
- **Neden:** İlk denemede örnekler fazla düzgündü; yanlış anlaşılan istekleri bulmak için gerçek yazım lazım (başkanın denemesinde "arkayi bulanik yap" ve "altina komik yazi yaz" yanlış araca gitti).
