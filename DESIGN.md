# Meme Atölyesi (Hombi Şop): tasarım kuralları

Sohbet ekranının (`meme.html`, `src/meme-app/meme.css`, `src/meme-app/meme.js`) görsel kuralları. Gelişmiş
editör (miniPaint, `index.html`) bu dosyanın kapsamında değil. Arayüzle ilgili her iş bu dosyaya uyar;
burada yazmayan bir karar gerekirse önce buraya eklenir, sonra koda geçer.

İlkeler ClickHouse'un tasarım analizinden (VoltAgent/awesome-design-md) uyarlandı: neredeyse siyah zemin,
tek parlak vurgu rengi yalnızca önemli yerde, süs yok, içerik koyu yüzeylerde. Onun renkleri, adı, logosu ve
yazı tipi alınmadı; renkler ve yazı tipleri bu uygulamanın kendi değerleridir.

## Yön

- **Ürün:** bilgisayarda çalışan, Türkçe konuşulan bir meme ve fotoğraf düzenleyici; arkadaşlar arası şaka.
- **Karakter:** şakacı, hızlı, elle yapılmış.
- **Dünya:** basılı meme kâğıdı, çıkartma, sarı fosforlu kalem.
- **Parlak an:** fotoğraf ve sonuç. Renk ve gölge orada; çerçeve (üst çubuk, araç kutusu, yazı kutusu)
  sakin kalır.
- **İmza:** kâğıt kenarlı baskı. Boş ekrandaki eğik örnek meme ve sohbetteki sonuçlar aynı kâğıt
  kenarını taşır; fotoğraf eklenince örneğin yerine geçen büyük fotoğraf ve yanındaki gelecek yüz de
  taşır; efektin üstüne gelince çıkan küçük önizleme ve Görünüm düğmelerinin aynı kutudaki açıklaması da taşır; başka hiçbir öğe taşımaz. Sonuçlar ve eklenen fotoğraflar düz durur (yalnız örnek eğiktir).

## Renkler

Hepsi `meme.css` içinde `:root` değişkeni olarak tanımlanır; kodda doğrudan renk kodu yazılmaz
(meme yazısının siyah kenarı `#000` ve beyaz harfi `#fff` hariç: onlar meme geleneğidir, tema değildir).

### Koyu tema (varsayılan, uygulanan)

| Değişken | Değer | Kullanım |
|---|---|---|
| `--bg-deep` | `#0f0f10` | Araç kutusu (yan çubuk) |
| `--bg` | `#141415` | Sayfa |
| `--surface` | `#1c1c1e` | Kart, yazı kutusu, ikincil düğme |
| `--surface-2` | `#262628` | Çip, kullanıcı balonu, üzerine gelme |
| `--surface-3` | `#313134` | Çipin üzerine gelme |
| `--line` | `rgba(237,237,237,.10)` | İnce çizgi (hairline) |
| `--line-strong` | `rgba(237,237,237,.18)` | Alan kenarı |
| `--text` | `#ededed` | Ana metin (zemine 15,7:1) |
| `--text-2` | `#b4b4b9` | İkincil metin (8,2:1) |
| `--muted` | `#a1a1a6` | Soluk metin, ipucu (en kötü zeminde 5,9:1) |
| `--accent` | `#f5b833` | Ana eylem, seçili, odak çerçevesi |
| `--accent-hover` | `#ffc94d` | Ana eylemin üzerine gelme |
| `--accent-ink` | `#1a1405` | Sarı üstündeki yazı (10,3:1) |
| `--danger` | `#ff7a7a` | Hata (6,7:1) |
| `--success` | `#6fcf8e` | Bitti / kaydedildi (8,9:1) |
| `--paper` | `#efece6` | Baskı kenarı (imza) |
| `--paper-ink` | `#2a2a2c` | Baskı kenarındaki küçük yazı (önizleme notu); iki temada aynı |

### Açık tema

`<html data-theme="light">` aynı değişkenlerin üstüne yazar; bileşenler değişmez. Seçim **Araçlar →
Tema** (Sistem / Koyu / Açık; tarayıcıda `meme_theme`). Sistem bilgisayarın açık/koyu ayarını izler.
`theme.js` sayfa çizilmeden önce, `<head>` içinde çalışır; açık sayfa bir an koyu yanıp sönmez. Tek
istisna: açık temada yan çubuk bir çiple aynı gri olduğu için oradaki çipler beyaz ve ince çizgili.

| Değişken | Değer | Not |
|---|---|---|
| `--bg-deep` | `#eeece8` | |
| `--bg` | `#f6f5f2` | |
| `--surface` | `#ffffff` | |
| `--surface-2` | `#eeece8` | |
| `--surface-3` | `#e3e0da` | |
| `--line` / `--line-strong` | `rgba(24,24,26,.10)` / `.18` | |
| `--text` | `#18181a` | 16,3:1 |
| `--text-2` | `#4a4a50` | 8,8:1 |
| `--muted` | `#5f5f66` | en kötü zeminde 5,4:1 |
| `--accent` | `#f5b833` | yalnız dolgu (düğme, seçili); üstünde `--accent-ink` |
| `--accent-line` | `#8a5a00` | sarının çizgi/yazı olarak kullanıldığı yer: odak halkası, seçili kenar, öneri simgesi (5,4:1); açık zeminde `#f5b833` çizgi ya da yazı olarak kullanılmaz (2,7:1). Koyu temada `#f5b833` |
| `--accent-hover` | `#e8a91f` | |
| `--scrim` | `rgba(24,24,26,.45)` | |
| `--shadow-dialog` / `--shadow-print` | yumuşak, nötr; baskı kenarında 1 px `--line-strong` halka | |
| `--danger` | `#b3261e` | 6,5:1 |
| `--success` | `#1e7a44` | 5,4:1 |
| `--paper` | `#ffffff` | baskı kenarı, `--line-strong` ile çevrili |

### Renk kuralları

- Sarı nadirdir: bir ekranda bir ana eylem (gönder, kur, kaydet), seçili durum ve klavye odağı. Başka
  her şey gri.
- Kırmızı yalnız gerçek hata; yeşil yalnız tamamlanan iş. Bir durum (hazır değil, kurulu değil) hata
  değildir, sakin bir karttır.
- Renk tek işaret olamaz: hata bir simgeyle ve ekran okuyucuya "Olmadı:" sözüyle de belli olur (WCAG 1.4.1).
- Metin 4,5:1, kontrol kenarları 3:1 kontrastın altına düşmez.

## Yazı

| Rol | Yazı tipi | Not |
|---|---|---|
| Arayüz | Bricolage Grotesque (değişken, 200–800) | `fonts/`, OFL 1.1 |
| Logo | Bungee Shade | yalnız "Hombi Şop" adı |
| Meme yazısı | Anton, Bebas Neue, Bangers (ve Impact) | yalnız meme metni ve örnek baskı |

Inter ya da başka bir varsayılan yazı tipi eklenmez. Yeni yazı tipi yalnız OFL ya da benzeri açık
lisansla, lisans dosyasıyla birlikte eklenir.

**Ölçek (px):** `12` künye/sayaç · `14` düğme, çip, ikincil metin · `16` gövde, mesaj, yazı kutusu ·
`20` pencere başlığı · `32` logo. Başka boyut kullanılmaz (şu an 13, 15, 17, 18 de var; bunlar en yakın
basamağa iner). Değişken adları: `--fs-xs`, `--fs-sm`, `--fs-md`, `--fs-lg`, `--fs-logo`.

**Ağırlık:** 400 gövde, 500 başlık ve ana düğme, 600 yalnız seyrek vurgu. Kalınlık değil boyut ve renk
hiyerarşi kurar.

**Türkçe:**
- Sayfa `lang="tr"` kalır; CSS `text-transform: uppercase` bu sayede i'yi İ'ye çevirir.
- JavaScript'te büyük/küçük harf için `toLocaleUpperCase('tr-TR')` / `toLocaleLowerCase('tr-TR')`
  kullanılır; düz `toUpperCase()` "i"yi "I" yapar.
- Yeni bir yazı tipi ı, ğ, ş, ç, ö, ü, İ, Ğ, Ş harfleriyle ekranda denenmeden kullanılmaz.
- Başlık ve etiketler cümle düzeninde yazılır ("Kayıtlı testler"); büyük harfle yazılmış etiket yok.

## Boşluk, köşe, gölge

**Boşluk:** 4 px ızgara. Basamaklar `4 8 12 16 20 24 32 48`. Bir grubun içi grupların arasından dardır
(araç kutusunda grup içi 8, gruplar arası 32).

**Köşe (px):** `4` baskı kâğıdı, klavye tuşu · `8` küçük iç kontrol (seçim kutusu) · `10` düğme, çip ·
`16` kart, mesaj kartı, ek çubuğu · `20` pencere · `24` yazı kutusu. İç köşe = dış köşe − aradaki boşluk
(en az 4). Değişkenler: `--r-xs --r-sm --r-md --r-lg --r-xl --r-bar`.

**Gölge:** yalnız iki tane. Pencere (`0 24px 64px rgba(0,0,0,.5)`) ve baskı kâğıdı
(`0 12px 32px rgba(0,0,0,.45)`). Koyu temada derinliği yüzey basamakları ve ince çizgiler verir.

## Bileşenler

- **Ana düğme:** sarı dolgu, `--accent-ink` yazı, 500, köşe 10, en az 32 px yükseklik.
- **Dokunmatik:** telefonda ya da dokunmatik ekranda (`pointer: coarse` veya 600 px altı) her kontrol
  en az 44 px yüksek; kare düğmeler 44×44.
  Bir ekranda bir tane.
- **İkincil düğme:** `--surface` zemin, `--line` kenar, `--text` yazı; üzerine gelince `--surface-2`.
- **Sessiz bağlantı:** yalnız metin, altı çizili ("Nasıl kullanılır?").
- **Simge düğmesi:** 40×40, simge 20 px, çizgi 1,6; adı `aria-label` ile.
- **Çip (araç kutusu, ek çubuğu):** `--surface-2`, köşe 10, en az 32 px; seçiliyse sarı dolgu.
- **Üst çubuk:** solda logo, sağda ayarlar. Bakım araçları (Eğitim, Beyin, Disk, Güncelle) ikincil
  kalır: sessiz düğme, logodan ayrık, dar ekranda tek bir menüde toplanabilir.
- **Araç kutusu (yan çubuk):** gruplar başlıkla (`h2`, sayfanın `h1`'inden sonra sıra atlamaz; 14 px, 500) ayrılır, altında soluk tek satır
  ipucu. Bir grupta görünür seçenek 8'i geçerse en çok kullanılanlar önde durur, kalanı "Daha fazla"
  altına girer.
- **Oturumun sonuçları:** araç kutusunun ilk grubu; 56 px kare küçük resimler (köşe 8, `--line-strong`
  kenar, üzerine gelince sarı), en yenisi önde. Tıklayınca sohbette o sonuca gider, odak sonuca geçer
  ve sonuç bir an sarı kenarla işaretlenir. Hiçbir yere kaydedilmez.
- **Toplu iş:** sonucun eylemlerinde sıradan bir düğme ("Diğerlerine de uygula (N)"); ilerleme düz bir
  satır ve "Durdur", çalışılan fotoğrafın üstünde. Özet sakin bir bot mesajı; "olmadı" sayısı hata kartı değil.
- **Yazı kutusu:** `--surface`, `--line-strong` kenar, köşe 24; odakta kenar sarı yarı saydam. Solda
  + ve Aa, sağda sarı gönder düğmesi.
- **Katman paneli:** sohbet ekranında yok; katmanlar gelişmiş editörde. Eklenirse araç kutusunun
  kurallarını izler (satır yüksekliği 32–36, simgeler tek sütunda).
- **Mesajlar:** kullanıcı balonu sağda `--surface-2`; uygulamanın metni düz; sonuç kâğıt kenarlı baskı;
  durum notu `--surface` kart; sohbet sütunu 800 px.
- **Yükleniyor:** iş sürerken üç nokta (yalnız gerçekten iş varken; hareket azaltmada durur), uzun işte
  sarı ilerleme çubuğu ve `role="status"` metni ("Model yükleniyor…"); iptal düğmesi her zaman var.
- **Hata:** `--surface` kart, kırmızı ince sol çizgi ve simge, metnin başında ekran okuyucu için
  "Olmadı:" ve varsa tek çözüm düğmesi ("Bir daha dene", "Hızlıya geç").
- **Pencere (dialog):** `--surface`, köşe 20, iç boşluk 20, başlık 20 px; düğmeler sağ altta, ana
  düğme en sağda.

## Hareket

Yalnız renk, saydamlık ve küçük ölçek geçişi; süre 150 ms, eğri `cubic-bezier(.2,0,0,1)`. Basınca
0,97 ölçek. Döngüsel hareket yalnız gerçek iş sürerken. `prefers-reduced-motion` açıkken hareket durur,
durum yine görünür.
Tek giriş hareketi: biten sonuç 200 ms'de belirir ve 4 piksel yukarı kayar (yalnız saydamlık ve
kaydırma). Başka hiçbir öğe girişte hareket etmez.

## Yapılmayacaklar

- Mor/mavi renk geçişleri, renkli parıltı (glow), renkli gölge, radyal "spot ışığı" lekeleri.
- Geçişli (gradient) yazı, büyük harfle aralıklı etiketler, italik vurgu.
- Kart içinde kart; her şeyi kart yapmak.
- Arayüz metninde ya da etiketlerde emoji; "Yeni ✨", "PRO" rozetleri.
- Ünlem işaretli arayüz metni ("Hazır!"); karşılama başlıkları.
- Yalnız renkle verilen bilgi.
- Ölçekte olmayan boyut, köşe, boşluk; kodda doğrudan renk kodu.
- Sonuç fotoğrafını eğmek, kırpmak ya da üstüne süs koymak: sonuç olduğu gibi görünür.
- Kullanıcı fotoğrafıyla tasarım denemesi; denemeler boş ya da örnek görsellerle yapılır.

## Denetim

Her arayüz değişikliğinden sonra: `npm test`, ekran görüntüsü (1280 ve 390 genişlik), erişilebilirlik
ağacına bakış (her kontrolün adı var mı, odak görünüyor mu) ve varsa Impeccable dedektörü
(`impeccable detect --json meme.html`).
