# Meme Atölyesi: masaüstünde çalıştırma

Bu depo miniPaint'in bir kopyasıdır; üstüne yapay zekâ ile görsel üretme/düzenleme ve meme yazısı eklendi.
Orijinal miniPaint belgeleri aşağıdadır.

1. **Python 3** kur: <https://www.python.org/downloads/> (Windows'ta kurulumda **"Add python.exe to PATH"** kutusunu işaretle).
2. Depoyu indir: GitHub'da **Code › Download ZIP**, sonra ZIP'i bir klasöre aç (ya da `git clone`).
3. **İlk kurulum:** başlatıcıya bir kez çift tıkla:
   - **Windows:** `Meme-Atolyesi-Windows.bat` ("Windows bilgisayarınızı korudu" çıkarsa: **Ek bilgi › Yine de çalıştır**)
   - **macOS:** `Meme-Atolyesi-Mac.command` (engellenirse: sağ tık › **Aç**)
   - **Linux:** `meme-atolyesi.sh`

   Paketler kurulur (internet gerekir, bir iki dakika sürebilir) ve **masaüstüne "Meme Atölyesi" simgesi** eklenir.
   Yeni bir sürümü ayıkladığında bu dosyaya bir kez yeniden çift tıkla: simge yeni klasöre bağlanır.
4. **Bundan sonra:** masaüstündeki **Meme Atölyesi** simgesine tıkla. **Opera GX kuruluysa Opera GX'te** açılır
   (varsayılan tarayıcın başka olsa bile). Opera yoksa Chrome veya Edge'in adres çubuğu olmayan kendi penceresinde
   açılır (pencereyi kapatınca uygulama da kapanır). Opera GX ve diğer tarayıcılarda yanında küçük bir pencere çıkar;
   uygulamayı oradaki **Uygulamayı kapat** ile kapat (sekmeyi kapatmak uygulamayı kapatmaz).
5. **Yapay zekâ için:** ilk açılışta `backend/.env` dosyası oluşur. Not Defteri / TextEdit ile aç,
   `OPENAI_API_KEY=` satırına anahtarını yaz, kaydet ve uygulamayı kapatıp yeniden aç.
   Meme yazısı (Aa) anahtar olmadan da çalışır. Her yapay zekâ isteği OpenAI hesabından ücret düşer.

### Yapay zekâyı bilgisayarında çalıştırma (OpenAI'siz)

Görseller OpenAI yerine kendi bilgisayarında üretilebilir: anahtar ve ücret gerekmez, kurulumdan sonra internet de gerekmez.

1. Uygulamayı aç. Yapay zekâ hazır değilse sayfada **"Yapay zekâyı bilgisayarıma kur"** düğmesi çıkar: ona bas.
   (Ya da klasördeki **`Yerel-Yapay-Zeka-Kur-Windows.bat`** dosyasına çift tıkla; macOS: `Yerel-Yapay-Zeka-Kur-Mac.command`, Linux: `yerel-yapay-zeka-kur.sh`.)
2. Siyah bir pencere açılır. NVIDIA ekran kartı varsa onu kullanan PyTorch kurulur, sonra modeller indirilir:
   toplam **15-20 GB**, internet hızına göre uzun sürebilir. Pencereyi kapatma.
3. Bitince sayfada **"Hazır!"** yazar; yeniden başlatmadan yazmaya başlayabilirsin. Siyah pencereyi Enter ile kapat.

- **Hız:** NVIDIA ekran kartında bir görsel birkaç saniye sürer; ilk istekte model yüklendiği için bir dakika kadar bekleyebilirsin. Ekran kartı yoksa işlemcide çalışır ve her görsel birkaç dakika sürebilir.
- **GTX 16 serisi (ör. GTX 1650) ve 4-6 GB'lık kartlar:** küçük model (sd-turbo, bir kerelik ~2,6 GB) yarım hassasiyette tamamen ekran kartına yüklenir, bilgisayarın belleğini yormaz. GTX 16 kartlarındaki siyah resim hatası için cuDNN benchmark ayarı açılır; yine siyah çıkarsa uygulama tam hassasiyete geçer ve bunu `backend/.local-ai.json` içinde saklar.
- **Kalite:** yerel modeller (SDXL-Turbo, InstructPix2Pix) ChatGPT kadar iyi değildir; özellikle resim içindeki yazıları bozuk çizer. Meme yazısı için **Aa**'yı kullan.
- **Sadece bir yeri değiştirmek (boyayarak):** sohbet sayfasında fotoğrafın yanındaki **Değişecek yeri boya** ile değişecek yeri fırçayla boya, sonra oraya ne gelmesini istediğini yaz (ör. "kaslı kollar"). Sadece o yer, bu iş için yapılmış bir doldurma modeliyle yeniden çizilir (Stable Diffusion 1.5 inpainting, yarım hassasiyette ~2 GB, 4 GB karta sığar; lisans CreativeML OpenRAIL-M). Yüz ve arka plan aynen kalır. Model indirilmemişse genel model doldurur (daha kaba). Modelin güvenlik filtresi bir sonucu gizlerse sayfa bunu söyler.
- **Yüz ifadesi: Uykulu / Şaşkın / Sinirli / Gülen:** kişi kendisi kalır, sadece ifadesi değişir. Yazıyla daha fazlası: `uykulu yap`, `sağdakini şaşkın yap`, `biraz sinirli yap`, `çok gülsün`, `kahkaha atsın`, `ağlayan yap`, `korkmuş`, `üzgün`, `iğrenmiş`, `sıkılmış`, `göz kırpsın`, `kendini beğenmiş`, `kafası karışmış`, `şok olmuş`. Yüz (kaşlar, gözler, burun, ağız, çene; saç değil) inpainting modeliyle kişinin kendi kimliği verilerek (IP-Adapter FaceID) ve ifade modele söylenerek yeniden çizilir; yüzün dış çizgisi ve burnu çizime rehber olur (ControlNet OpenPose), böylece kafa aynı duruşta ve aynı şekilde kalır ama kaşlar, gözler ve ağız yeni ifadeye göre çizilir. Çizilen yüz kişiye yeterince benziyorsa (ArcFace 0,5 ve üstü) olduğu gibi kalır; benzemiyorsa (küçük ya da bulanık bir yüz) kimlik yüz değiştiriciyle bir kez daha verilir, bu da ifadeyi biraz yumuşatır. Yeni yüz fotoğrafa yüz genişliğinin %6'sı kadar yumuşak bir geçişle karışır (kenarda çizgi kalmasın diye), greni ve JPEG kalitesi fotoğrafa eşitlenir; yüzün önündeki el ya da nesne korunur. `biraz` daha az, `çok` daha fazla değiştirir. Yüz değiştirmenin modellerini kullanır (yalnızca ticari olmayan kullanım).
- **Görünüm: Kaslı yap / Hafif fit / Yakışıklı:** duruşu, kıyafeti ve ışığı koruyarak sadece vücudu ya da sadece yüzü değiştirir. Kaslı yap ve Hafif fit yalnızca çıplak teni (kollar, boyun) ve vücudun dış kenarını yeniden çizer; tişörtün ortası ve üstündeki yazı olduğu gibi kalır, dövme ya da logo eklenmez. Ardından ikinci adımda göğüs ayrıca, orta güçte ve çizgiler korunarak çizilir (göğüs kasları tişörtün altında belirginleşir); tişörtteki yazı ve logo pikselleri sonra asıl fotoğraftan birebir geri konur. Yazıyla da olur: `göğüs kası ekle`, `kaslı yap`. Vücut, kişiyi arka plandan ayıran bir modelle bulunur (PP-HumanSeg, OpenCV model zoo, ~6 MB, Apache 2.0, PaddlePaddle Authors; lisans `backend/models/human_segmentation_pphumanseg.LICENSE`), böylece masa, duvar gibi şeyler değişmez. 4 GB'lık kartlarda model parça parça hesaplanır (attention/VAE slicing), ekran kartı sürücüsü aşırı yükte sıfırlanmasın diye. Boyadığın bir yer varsa orası değişir. Doldurmada DPM++ 2M Karras örnekleyici, 20 adım.
- **Güvenlik filtresi:** doldurma modelinin güvenlik filtresi açık kalır, ama çıplak kolları ve kasları sık sık çıplaklık sandığı için kararı uygulama verir: filtrenin işaretlediği bir sonuç, fotoğraftakinden belirgin biçimde fazla çıplak ten göstermiyorsa (en fazla iki yüz büyüklüğünde alan) gösterilir; gösteriyorsa iki kez daha denenir, olmazsa gizlenir. Kişiyi soyan ya da çıplak gösteren istekler hiç çizilmeden reddedilir.
- **Son rötuş:** her vücut ya da karakter değişiminden sonra yeni çizilen yer bir kez daha, hafifçe (güç 0,3) ve çizgileri korunarak çizilir; eğri ya da erimiş görünen yerler (eller, kol çizgileri, kenarlar) böyle düzelir. Ardından fotoğrafın kendi kumlanması yeni çizilen yere eklenir, böylece plastik gibi pürüzsüz görünmez. İlerleme çubuğunda “Son rötuş” olarak görünür. Kapatmak için `.env` içinde `LOCAL_REFINE=0`.
- **Yüz değiştir, iki yol:** başka bir fotoğraftaki kişinin yüzü, düzenlenen fotoğraftaki en büyük yüze konur (`herkesin yüzünü değiştir`: bütün yüzler). Yüzü gelecek fotoğraf, fotoğrafın yanındaki **+ Yüz fotoğrafı** ile eklenir (ya da + ile iki fotoğraf birden seçilir: ilki düzenlenir, ikincisi yüzdür); eklenmemişse düğmeye basınca sorulur. Sonra düğmeyle ya da yazıyla:
  - Fotoğrafları seçerek ya da kopyalayıp art arda yapıştırarak (Ctrl+V) ekleyebilirsin, tek seferde en fazla 10 tane. İlki düzenlenir, ikincisi yüz olur, diğerleri alttaki çubukta bekler (her birinde Düzenle / Yüz yap / ×). Yazıyla da seçebilirsin: `soldakinin suratını sağdakine koy`, `üçüncü fotoğraftaki yüzü ilkine koy` (soldaki/ilk, sağdaki/ikinci, üçüncü … onuncu, sonuncu; sıra ekleme sırasıdır).
  - **Yüzü uyarla** (`yüzümü koy`, `face swap`): kişinin kimliği bu yüze çizilir; bu fotoğraftaki duruş, ifade ve ışık kalır. InsightFace'in inswapper_128 (fp16) ve ArcFace w600k_r50 modelleri. Ardından bütün kafa (yüz, saç, kulaklar) inpainting modeliyle, kişinin kimliği verilerek yeniden çizilir (IP-Adapter FaceID, h94; ~90 MB, ilk seferde iner): başka fotoğraftan gelen yüz, bu fotoğrafta çekilmiş gibi, saçı da kişininkine benzer şekilde çizilir; gövde, duruş ve arka plan kalır. Sonra yüz bir kez daha değiştirilir (yalnızca kaşların altı; üstte saç çizildiği gibi kalır), kafanın netliği fotoğrafınkine yarı yarıya yaklaştırılır ve kafanın çevresindeki arka plan fotoğrafın kendisinden geri konur. Bulanık bir memede kişinin başka bir fotoğrafına benzerlik (ArcFace) yalnız yüz değiştirmeyle 0,63, yeniden çizimle 0,68-0,69 (aynı işi yapan büyük bir çevrimiçi modelin sonucu 0,52). Çizimden önce eski yüzün 68 noktası okunur (çene, kaşlar, gözler, burun, dudaklar; FAN 2dfan4, BSD-3, ~100 MB, ilk seferde iner) ve çizime rehber verilir (ControlNet 1.1 OpenPose, ~0,7 GB): yeni kafa eski yüzün duruşunu ve ifadesini (açık ağız, dönük ya da eğik kafa) korur; bu, modele yazıyla da söylenir. Çizilen yüze eski yüzün bu ışıktaki ten rengi büyük ölçüde, parlaklığı ve ışık-gölgesi (hangi yanı aydınlık) yarı yarıya verilir; yoksa yüz soluk ve düz ışıklı, yapıştırılmış gibi durur. Son olarak kişinin kendi fotoğrafındaki cildin ince dokusu (gözenekler, küçük ton farkları) yeni yüzün cildine (gözler, kaşlar, burun ve ağız hariç) işlenir: yüz fotoğrafında kameraya dönük yanağın bir parçası, yeni yüzün boyutunda, parlaklığa göre oranlanarak (karanlıkta çekilmiş bir selfie de yeterli doku verir) döşenir; çizilen yüz böylece plastik gibi pürüzsüz durmaz (bulanık memede benzerlik 0,665'ten 0,676'ya). Yanakta saç, el ya da gölge varsa bu adım atlanır. Dengeli hızda kafa iki, Kaliteli'de üç kez çizilir ve kişiye en çok benzeyen (ArcFace) seçilir. Ekran kartında yaklaşık 40-60 saniye daha sürer; kapatmak için `.env` içinde `LOCAL_REDRAW=0`. FaceID da InsightFace modellerini kullandığı için yalnızca ticari olmayan kullanım içindir. Yüzün önünde bir şey varsa (el, bardak, mikrofon, telefon) bulunur ve yeni yüzün üstüne fotoğraftan geri konur; el yanağın ya da ağzın önündeyse yeni yüz onun arkasında kalır (XSeg, DeepFaceLab'ın yüz maskesi modeli, FaceFusion'ın dağıttığı `xseg_1.onnx`, ~70 MB, ilk seferde iner; **GPL-3.0** lisanslı, uygulamayı başkalarına dağıtırsan bu lisansın yükümlülükleri doğabilir). Sakal, kaşların üstündeki saç ve tek başına dudaklar yüzün önündeki şey sayılmaz. Kapatmak için `.env` içinde `LOCAL_OCCLUSION=0`. **Birkaç fotoğraf:** “+ Yüz fotoğrafı” ile aynı kişinin 2-5 fotoğrafı birden seçilebilir (ya da tepsideki bir fotoğrafta **Aynı kişi**); kimlikleri (ArcFace) ortalanır, böylece tek fotoğrafın ışığı, açısı ve ifadesi kimliğe karışmaz. Başka birinin fotoğrafı ya da yüzsüz bir fotoğraf ortalamaya katılmaz. **Saç:** yüz fotoğrafının yanındaki **Saçın / Rengi** seçimi (kısa kıvırcık, siyah...) kafa yeniden çizilirken modele söylenir; bu tarayıcıda saklanır. **Gözlük:** kişinin fotoğrafında gözlük yoksa eski yüzün gözlüğü önce silinir (inpainting) ve kafa gözlüksüz çizilir; varsa gözlükle çizilir. Gözlüğü yüz ayrıştırma modeli bulur (BiSeNet, yakhyo/face-parsing, kod MIT, ağırlıklar CelebAMask-HQ ile eğitildiği için yalnızca ticari olmayan kullanım; ~94 MB, ilk seferde iner); çok bulanık bir yüzde gözlüğü göremeyebilir, kafa yine de gözlüksüz çizilir. **Uyarılar:** yüz fotoğrafındaki yüz küçük, karanlık ya da yana dönükse sonucun altında söylenir. **JPEG:** meme düşük kaliteli bir JPEG ise (8 piksellik bloklar görünüyorsa) yeni yüz de aynı kalitede JPEG'lenir; tertemiz bir yüz bloklu bir memede yapıştırılmış gibi durur. Kaçırılanı elle düzeltmek için sonucun altındaki **Önündekini koru** düğmesi: yüzün önünde olup kaybolan şeyi fırçayla boya, boyanan yer yüz değişmeden önceki hâline döner (geri alınabilir yeni bir adım olarak).
  - **Yüzü olduğu gibi koy** (`yüzümü olduğu gibi koy`, `komple yüzümü yapıştır`): yapay zekâ hiç piksel çizmez; yüz tamamen öteki fotoğraftan gelir. Yüz bu kafanın duruşuna göre döndürülüp ölçeklenir (ters yöne bakıyorsa aynalanır), sonra gözler, burun ve ağız köşeleri bu yüzdekilerin yerine oturacak şekilde esnetilir (thin-plate spline; çok farklı yüzlerde yırtılmasın diye yalnızca bir kısmı). Bu yüzün ışığı ve gölgesi (hangi yanı aydınlık) aktarılır, ten dokusu kalır; rengi ve netliği eşitlenir, kenarı Poisson karışımıyla oturtulur. Yüzün teni saç çizgisine kadar ve her zaman kaşlardan çeneye kadarki bölümü alınır; yanındaki saç ya da arka plan gelmez. Piksel çizilmediği için ifade değişmez (ağız kapalıysa kapalı kalır).
  - **Kafayı değiştir** (`kafamı koy`, `saçımla birlikte koy`, `head swap`): yüz saçıyla birlikte, kendi pikselleriyle konur. Önce eski kafa tamamen silinir (boş bir manken gibi): kafanın yeri çevresindeki odayla, çenenin altı (sakal) alttaki yaka ya da tişörtle doldurulur; ekran kartı varsa bu alan inpainting modeliyle arka plan, boyun ve yaka olarak yeniden çizilir. Sonra yeni kafa, fotoğrafındaki pozuyla (aynalanmadan, nereye bakıyorsa oraya bakarak) eskisinin yerine oturtulur: yalnızca boyuna göre eğilir, ölçeklenir ve taşınır; eski yüzün rengi, ışığı (hangi yanı aydınlık) ve netliği verilir ve hafifçe (güç 0.35) yeniden çizilerek fotoğrafa oturtulur. Yüzü olduğu gibi koy'da, yüz fotoğrafında yüzün bir yanı görünmüyorsa (yandan çekilmiş) ve bu yüz öne bakıyorsa, eksik kalan yer yüzün öbür yanından aynalanarak doldurulur; görünen yan olduğu gibi kalır. Yüzü tamamlar ama benzerliği biraz düşürebilir (yüzler tam simetrik değil); kapatmak için `.env` içinde `LOCAL_FAR_SIDE=0`, Kafayı değiştir'de de açmak için `LOCAL_FAR_SIDE=1`. Sonucun altındaki **Kafayı ayarla** düğmesiyle kafayı kendin oturtabilirsin: sola/sağa, yukarı/aşağı taşı, büyüt/küçült, döndür; her basışta hızlı bir önizleme (yapay zekâsız) görünür, **Uygula** deyince son hâli yapay zekâyla oturtulur.
  - İkisinde de yüz biçiminde (oval) bir alan değişir ve yüz, fotoğrafın netliğine (bulanık bir memede bulanık) ve tenine eşitlenir. Yüzü uyarla'da yüz üç kez değiştirilir, her seferinde bir öncekinin sonucu üzerinde: eski yüzden daha az kalır (bulanık bir memede, kişinin başka bir fotoğrafına benzerlik ArcFace ile 0,60'tan 0,66'ya çıktı). Yüzü uyarla'da ve Kafayı değiştir'de ardından yalnızca yüzün kenarı inpainting modeliyle hafifçe (güç 0.3) yeniden çizilir, birleşme yeri kaybolur; yüzün ortası (gözler, burun, ağız) olduğu gibi kalır, çünkü model yüzü kendi sevdiği bir yüze doğru kaydırıp kişiye daha az benzetiyor. Yüz iyileştirici (GFPGAN) denendi ama benzerliği düşürdüğü için kullanılmıyor. `LOCAL_SWAP_BLEND=0` bu adımı kapatır.
  - Modeller ilk kullanımda indirilir (yaklaşık 450 MB, `backend/models/`, SHA-256 ile denetlenir), FaceFusion'ın model deposundan (github.com/facefusion/facefusion-assets); işlemcide onnxruntime ile çalışır. **Lisans:** InsightFace bu modelleri yalnızca ticari olmayan kullanım için yayınlıyor; kişisel kullanım için uygun, satılan bir uygulamada kullanılamaz. Yalnızca kendi fotoğrafların ya da izni olan kişilerin fotoğraflarıyla kullan.
- **Doğal görünüm:** yeni çizilen yer fotoğrafa oturtulur: kenarında fotoğrafla buluştuğu yerdeki renk kayması ve parlaklık farkı giderilir (Lab), fotoğraftan yumuşak kaldıysa keskinleştirilir, fotoğrafın kumlanması eklenir. Işık ve keskinlik eşitleme, var olanı koruyan değişikliklerde yapılır (Kaslı yap, saç, yüz, rötuş); yeni kostüm ya da arka planda sadece kumlanma eşitlenir. **Doğal yap** düğmesi (ya da `düzelt`, `rötuş yap`, `doğal yap`) kolları, boynu ve vücut kenarını hafifçe yeniden çizip bu adımlardan geçirir; tişört yazısı, yüz ve arka plan aynı kalır.
- **Netleştir (yapay zekâ ile büyütme):** **Netleştir** düğmesi ya da `netleştir`, `hd yap`, `daha net yap`: fotoğraf, eksik pikselleri kendisi çizen küçük bir ağla yeniden çizilir (Real-ESRGAN realesr-general-x4v3, Xintao Wang ve diğ., ~5 MB, BSD 3-Clause, `backend/models/realesr-general-x4v3.LICENSE`; ağ uygulamanın içinde sadece torch ile kurulur, ek paket gerekmez). Küçük fotoğraflar 1536 piksele kadar (en çok iki katı) büyür, büyükler kendi boyutunda daha net çıkar; fotoğrafın kendi dokusu geri eklenir ki ten rötuşlu gibi durmasın. Ayrıca her değişiklikte yapay zekânın 640 pikselde çizdiği yer fotoğrafın boyutuna bu ağla büyütülür, gerdirilmez.
- **+ menüsü:** fotoğraf yokken **+** fotoğraf seçtirir; fotoğraf varken yapılabilecekleri açar: **Fotoğraf ekle**, Görünüm, Efektler, Tarifler ve Karaktere dönüştür. Bir şey seçince ya da Esc ile kapanır.
- **Efektler (yapay zekâsız, anında):** `VHS yap`, `glitch`, `eski gazete gibi`, `eski fotoğraf`, `piksel sanat`, `kızarmış meme`, `siyah beyaz`, `çizgi roman`, `aynala` ya da **+** menüsündeki **Efektler**; `az`/`çok` ile gücü değişir. Yapay zekâ ve internet kullanmaz, aynı fotoğrafta hep aynı sonucu verir.
- **Yapı taşları:** `çerçeve ekle` (`siyah çerçeve`, `kalın çerçeve`), `kare yap` / `4:5` / `hikâye yap` (Instagram oranı: fotoğraf kesilmez, boşluk bulanık hâliyle dolar), `öncekiyle yan yana koy` / `alt alta koy` (son değişiklikten önceki hâliyle birleştirir).
- **Tarifler:** birkaç adımı adıyla tekrar çalıştırır, beyin ve internet gerekmez. Hazır gelenler: **Önce / Sonra** (kaslı hâli, fotoğrafın kendisiyle yan yana, ÖNCE | SONRA yazılı) ve **Beklenti / Gerçek**. Adını yazmak (`önce sonra yap`) ya da **+** menüsündeki **Tarifler**'den seçmek yeter. Beyin birkaç adımlı bir işi yapınca altında **Tarif olarak kaydet** çıkar; ad verince tarif `backend/recipes.json` içinde saklanır (Güncelle silmez), × ile silinir. Bir tarif yalnızca uygulamanın kendi araçlarının adımlarıdır, kod içermez; her adım kaydedilirken ve çalışırken denetlenir.
- **Beyin (Gemini, isteğe bağlı):** üstteki **Beyin** düğmesinden Google AI Studio'nun ücretsiz bir Gemini anahtarı girilirse (aistudio.google.com → Get API key; kart gerekmez), kurallarımın anlamadığı, birkaç adımlı ya da fikir isteyen mesajlar beyne sorulur: `beni kaslı yap sonra üstüne "güç bende" yaz`, `bu fotoğrafa komik bir yazı bul` (3 seçenek sunar, tıklayınca yazar), `yazıyı değiştir, daha komik olsun`, `şu an trend olan meme ne?`. Beyin isteği uygulamanın kendi araçlarının adımları olarak planlar (en fazla 8 adım; ifade, saç, kıyafet, arka plan, vücut, yüz, yüz değiştirme, yazı, netleştirme, rötuş, bütün resim, geri alma); adımlar sırayla, her biri bir öncekinin sonucu üzerinde çalışır ve sohbette liste olarak görünür. Uygulamanın henüz yapamadıklarını (düşünce/konuşma balonu, hazır şablonlar, internette arama) yapmış gibi davranmaz ve asla kod yazmaz: bunun yerine geliştirici için bir **araç talebi** hazırlar; **Talebi kopyala** ile kopyalanır (fotoğraf eklenmez), bekleyen talepler Beyin penceresinde durur (**Hepsini kopyala**, **Temizle**). Basit komutlar (`kaslı yap`, `yüzümü koy`, `geri al`) beyne gitmez, internetsiz ve anında çalışır. **Gizlilik:** Google'a yalnızca mesajın, son birkaç mesaj ve kaç fotoğraf olduğu gider, **fotoğraf asla gönderilmez**; ücretsiz katmanda Google gönderilen yazıları ürünlerini geliştirmek için kullanabilir. Anahtar `backend/.env` içinde `GEMINI_API_KEY` olarak saklanır, sayfaya geri gönderilmez ve yalnızca Google'a (generativelanguage.googleapis.com) gider. Model `BRAIN_MODEL` (varsayılan `gemini-flash-lite-latest`, Google'ın en yeni Flash-Lite modeline giden takma adı), kapatmak için `BRAIN=off` ya da Beyin penceresindeki kutu. Ücretsiz katmanın günlük ve dakikalık bir sınırı var (birkaç yüz istek; Google zaman zaman değiştiriyor); dolarsa uygulama bunu söyler ve kendi kurallarıyla devam eder. Günlük istek sayısı Beyin penceresinde görünür (`backend/brain-usage.json`).
- **Güncelle:** üstteki **Güncelle** düğmesi, uygulamanın GitHub'daki en yeni sürümünü indirip klasörün üzerine yazar ve uygulamayı kendiliğinden yeniden açar. Yeni sürüm varsa düğmede turuncu bir nokta görünür. Bu bilgisayara ait dosyalara dokunulmaz (`backend/.env`, Python ortamları, tarayıcı profili, kayıtlar, indirilmiş modeller). Depo gizli olduğu için bir kez, sadece okuma izni olan bir GitHub anahtarı (fine-grained token, Contents: Read-only) girilir; `backend/.env` içinde `UPDATE_TOKEN` olarak saklanır ve yalnızca GitHub'a gönderilir. Depo ve dal `UPDATE_REPO`, `UPDATE_BRANCH` ile değiştirilebilir.
- **Çizgileri koruma (ControlNet):** vücut değişiminde ve karakter modlarında fotoğraftaki kişinin çizgileri (duruş, eller, tişört yazısı) OpenCV ile çıkarılır ve ControlNet 1.1 Canny modeliyle takip edilir (`lllyasviel/control_v11p_sd15_canny`, fp16 ~0,7 GB, CreativeML OpenRAIL-M; kurulumda indirilir). Kişinin dış kenarı serbest bırakılır, böylece kollar ve omuzlar büyüyebilir; oda da değişebilir. Model yoksa ya da indirilemezse doldurma onsuz çalışır. Başka bir model için `LOCAL_CONTROLNET_MODEL`.
- **Hız ayarı:** üst çubuktaki **Hız** seçimi (yerel yapay zekâda görünür): **Hızlı** daha az adım (yaklaşık %40 daha kısa), en fazla 512 piksel çizim, son rötuş ve çizgileri koruma (ControlNet) kapalı; **Dengeli** (varsayılan) 20 adım, ikisi de açık; **Kaliteli** %50 daha fazla adım, çizim boyutu ekran kartının kaldırabildiği kadar (4 GB'ta 640 piksel). Seçim `backend/.local-ai.json` içinde saklanır; `.env` içindeki `LOCAL_INPAINT_STEPS` / `LOCAL_EDIT_STEPS` her zaman önce gelir.
- **İlerleme:** beklerken "Adım 7/20 · yaklaşık 12 sn kaldı" ve bir ilerleme çubuğu görünür (`GET /api/progress`).
- **Sanal bellek:** Windows'ta RAM ve sanal bellek 16 GB'tan azsa sayfa ve kurulum, sanal belleği 16-24 GB'a çıkarmanın adımlarını gösterir.
- **Karaktere dönüştür (yüz aynı kalır):** fotoğraf ekleyince **+** menüsünde **Büyücü, Süper kahraman, Mogger King, Şövalye, Viking, Astronot** düğmeleri çıkar; adını yazmak da yeter ("mogger king yap"). Uygulama yüzü bulur (YuNet yüz bulucu, OpenCV ile, `backend/models/`, ~230 KB, MIT lisansı, Shiqi Yu / OpenCV model zoo; lisans metni `backend/models/face_detection_yunet.LICENSE`) ve yüze dokunmadan saçı, kıyafeti ve arka planı yeniden çizer. **+ Yeni mod** ile uygulamada olmayan bir modu adı ve tarifiyle (Türkçe olabilir) kendin eklersin; bu tarayıcıda saklanır.
- **İsteğe göre araç (yönlendirici, `src/meme-app/router.js`):** fotoğraf varken yazdığın istek okunur ve ona uygun araç seçilir; seçilen araç mesajında yazar. "arka planı uzay yap" → sadece arka plan (kişi aynı kalır); "takım elbise giydir" → kıyafet; "sarı saç yap" → saç; "güneş gözlüğü tak", "sakal ekle" → yüz (az); "kaslı yap" → vücut; `üstüne "GÜÇ BENDE" yaz` → gerçek yazı tipiyle yazı (yapay zekâsız); geri kalan her şey ("kış yap") → bütün resim. Boyadığın bir yer varsa her zaman orası değişir. Tek fotoğrafta birden çok kişi varsa yer söyleyebilirsin: `soldaki adamın yüzünü sağdakine koy`, `yüzlerini değiştir` (iki yüz yer değiştirir), `benim yüzümü ortadakine koy`, `sağdakini kaslı yap`, `ortadakine gözlük tak` (soldaki, ortadaki, sağdaki, 1. … 10. kişi; soldan sayılır). `biraz`, `hafif` değişimi azaltır; `çok`, `aşırı`, `iyice` artırır. `geri al` bir önceki hâline döner, `bir daha` / `tekrar dene` son isteği aynı fotoğrafta yeniden dener. Vücut ve yüz isteklerinde modele istenen görünümün İngilizce tarifi de gider (ör. kaslı → muscular man, broad shoulders). Bütün resmi değiştiren bir isteğe gidildiğinde mesajında bu yazar, yanlış anlaşıldıysa hemen görürsün. Yönlendiricinin örnekleri `npm test` ile denenir (`src/meme-app/router.test.mjs`).
- **Gerçekçi doldurma modeli:** kurulum, fotoğraf gerçekçiliği için eğitilmiş SD 1.5 doldurma modelini indirir (önce Lykon/absolute-reality-1.6525-inpainting, olmazsa Uminosachi/realisticVisionV51_v51VAE-inpainting, olmazsa sd-legacy/stable-diffusion-inpainting; hepsi ~2 GB, lisans CreativeML OpenRAIL-M). Bilgisayarda hangisi varsa istekler önce onu kullanır, istek sırasında indirme beklenmez. 4 GB kartta 640 piksele kadar çalışır.
- **Meme yazı tipleri:** Aa modunda Impact (Windows'la gelir), Anton, Bebas Neue ve Bangers seçilebilir; seçim hatırlanır. Anton, Bebas Neue ve Bangers `src/meme-app/fonts/` içinde, SIL Open Font License 1.1 (Anton Project Authors, Dharma Type, Bangers Project Authors; Google Fonts deposundan). Türkçe harflerin hepsi var.
- **Türkçe istekler:** resim modelleri yalnızca İngilizce anlar. Türkçe yazdığın istek önce bilgisayarında İngilizceye çevrilir (Helsinki-NLP/opus-mt-tr-en, ~300 MB, lisans CC BY 4.0, Helsinki Üniversitesi Language Technology Research Group); sayfada modele giden İngilizce metin gösterilir.
- **Lisans:** modeller kişisel kullanım için uygundur; ticari kullanımda Hugging Face'teki model sayfasındaki lisansa bak.
- **OpenAI'ye geri dönmek için:** `backend/.env` içinde `AI_PROVIDER=openai` yaz.
- Modeller ev klasöründeki Hugging Face önbelleğinde (`.cache/huggingface`) durur; uygulamanın yeni bir sürümü onları yeniden indirmez.

**Tarayıcıyı elle seçmek için:** `backend/.env` dosyasına `APP_BROWSER=opera` (Opera GX),
`APP_BROWSER=auto` (Chrome/Edge uygulama penceresi) ya da `APP_BROWSER=default` (varsayılan tarayıcı) yaz,
kaydet, uygulamayı yeniden aç. Opera GX bulunamazsa yerini `OPERA_PATH=` satırına yaz
(örneğin `C:\Users\sen\AppData\Local\Programs\Opera GX\opera.exe`).
Her açılışta hangi tarayıcının seçildiği `backend/launch.log` dosyasına yazılır.
Uygulama açıkken herhangi bir tarayıcıya `http://localhost:8787` yazarak da açabilirsin.

Klasörü taşırsan simge çalışmaz: başlatıcıya yeniden çift tıkla (`backend/.venv` klasörünü silip) ki kurulum ve simge yenilensin.
Bir sorun olursa ayrıntılar `backend/launch.log` dosyasındadır.

Uygulama yalnızca bu bilgisayarda (`localhost`) çalışır; ağdaki başka cihazlar erişemez.
Gelişmiş editör sağ üstteki **Gelişmiş editör** bağlantısındadır.

---

# miniPaint

Online image editor lets you create and edit images using HTML5 technologies. No need to buy, download, install, or have outdated flash. No ads. Key features: layers, filters, open source Photoshop alternative.

miniPaint operates directly in the browser. You can create images by pasting from the clipboard (ctrl+v) or uploading from the computer (_using menu or drag & drop_). Nothing will be sent to any server. Everything stays in your browser. 

## URL:
**https://viliusle.github.io/miniPaint/**

## Preview:
![miniPaint](https://raw.githubusercontent.com/viliusle/miniPaint/master/images/preview.gif)
(generated using miniPaint)

**Change log:** [/miniPaint/releases](https://github.com/viliusle/miniPaint/releases)

## Browser Support
- Chrome
- Firefox
- Opera
- Edge
- Safari
- Yandex

## Features

**Files**: open images, directories, URLs, data URLs, drag and drop, save (PNG, JPG, BMP, WEBP, animated GIF, TIFF, JSON (layers data), print.

**Edit**: undo, cut, copy, paste, selection, paste from the clipboard.

**Image**: information, EXIF, trim, zoom, resize (Hermite resample, default resize), rotate, flip, color corrections (brightness, contrast, hue, saturation, luminance), automatic color adjustment, grid, histogram, negative.

**Layers**: multi-layer system, differences, merging, flattening, transparency support.

**Effects**: black and white, blur (box, gaussian, stack, zoom), bulge/pinch, denoise, desaturation, dither, dot screen, edge, emboss, enrich, gamma, grains, grayscale, heatmap, jpg compression, mosaic, oil, sepia, sharpen, solarize, tilt shift, vignette, vibrance, vintage, blueprint, night vision, pencil, also instagram filters: 1977, aden, clarendon, gingham, inkwell, lo-fi, toaster, valencia, x-pro ii.

**Tools**: pencil, brush, magic wand, eraser, fill, color picker, letter, crop, blur, sharpener, desaturation, clone, borders, sprites, keypoints, color zoom, change color, restore transparency, content fill. 

**Help**: keyboard shortcuts, translation.

## Embed
To embed this app on another page, use the following HTML code:

    <iframe style="box-sizing:border-box; width:100%; height:100vh;" id="miniPaint" src="https://viliusle.github.io/miniPaint/" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>

## Build instructions
See [Wiki > Build instructions](https://github.com/viliusle/miniPaint/wiki/Build-instructions)

## Wiki
See [Wiki](https://github.com/viliusle/miniPaint/wiki)

## Contributors
<a align="center" href="https://github.com/viliusle/miniPaint/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=viliusle/miniPaint" />
</a>

## License
MIT License

## Support
Please use the GitHub issues for support, feature requests and bug reports, or contact us by sending an email to www.viliusl@gmail.com.
