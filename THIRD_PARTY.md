# Üçüncü taraf bileşenler ve lisansları

Meme Atölyesi'nin kendi kodu dışında kullandığı kod, font, model ve paketlerin listesi. Kod, model ağırlığı ve font lisansları birbirinden ayrıdır; bir bileşenin kodu serbest olsa bile ağırlıkları kısıtlı olabilir.

Bu liste hukuki görüş değildir. Kişisel kullanımda da lisans koşulları geçerlidir. Uygulamayı paylaşmadan ya da ticari kullanmadan önce "Durum" sütununda doğrulanmamış görünen her satırı kendi kaynağından kontrol et.

`backend/test_third_party.py`, kodda adı geçen her modelin ve paketin bu listede olup olmadığını denetler. Yeni bir model ya da paket eklenirse önce buraya yazılmalı.

## Durum sütunu ne anlama gelir

| Durum | Anlamı |
|---|---|
| metin repoda | Lisans metni bu depoda duruyor ve okundu. |
| paket bildirimi | Paketin kendi bilgisinde (metadata, `package.json`) yazan lisans. Değerler geliştirme ortamındaki kurulumdan alındı; senin bilgisayarındaki sürüm farklı olabilir. Lisans metni satır satır incelenmedi. |
| beyan, doğrulanmalı | Lisans yalnızca bizim kod yorumlarımızda ya da README'de yazıyor; gerçek lisans metni burada görülmedi. Kaynağından doğrulanana kadar serbest varsayılmamalı. |
| dikkat | Kısıtlayıcı lisans: ticari olmayan kullanım, copyleft (GPL) ya da araştırma amaçlı. |

## Uygulamanın tabanı

| Bileşen | Lisans | Durum | Not |
|---|---|---|---|
| miniPaint (ViliusL) | MIT | metin repoda (`MIT-LICENSE.txt`) | Telif bildirimi korunmalı. |

## Tarayıcı tarafı (miniPaint bağımlılıkları, `package.json`)

| Paket | Sürüm | Lisans | Durum | Not |
|---|---|---|---|---|
| alertifyjs | 1.14.0 | GPL-3.0 | paket bildirimi + LICENSE dosyası okundu; **dikkat** | miniPaint'ten gelir, `dist/bundle.js` içine gömülü ve `src/js` altında 95 dosyada kullanılıyor. Kişisel kullanımda sorun yok. Uygulama dağıtılırsa GPL-3.0 yükümlülükleri (kaynak kodu sunma, aynı lisans) doğar. Değiştirmek ayrı bir iştir. |
| @babel/runtime | 7.29.2 | MIT | paket bildirimi | |
| blueimp-canvas-to-blob | 3.29.0 | MIT | paket bildirimi | |
| exif-js | 2.3.0 | MIT | paket bildirimi | |
| file-saver | 2.0.5 | MIT | paket bildirimi | |
| fuzzysort | 1.9.0 | MIT | paket bildirimi | |
| gif.js.optimized | 1.0.1 | MIT | paket bildirimi | |
| hermite-resize | 2.2.10 | MIT | paket bildirimi | GitHub'dan (viliusle/Hermite-resize). |
| jquery | 3.7.1 | MIT | paket bildirimi | |
| pica | 7.1.1 | MIT | paket bildirimi | |
| semver-compare | 1.0.0 | MIT | paket bildirimi | |
| uuid | 8.3.2 | MIT | paket bildirimi | |
| webfontloader | 1.6.28 | Apache-2.0 | paket bildirimi | |

Derleme araçları (`devDependencies`: babel, webpack ve yükleyicileri) yalnızca geliştirmede kullanılır, uygulamaya girmez.

## Python kafesi (Pyodide)

| Bileşen | Lisans | Durum | Not |
|---|---|---|---|
| Pyodide (`cage.py`, npm'den ya da jsDelivr'den ilk kullanımda) | MPL-2.0 olarak bilinir | beyan, doğrulanmalı | İçindeki NumPy ve Pillow'un kendi lisansları vardır. |

## Fontlar (`src/meme-app/fonts/`)

| Font | Lisans | Durum |
|---|---|---|
| Anton | SIL OFL 1.1 | metin repoda (`OFL-anton.txt`) |
| Bangers | SIL OFL 1.1 | metin repoda (`OFL-bangers.txt`) |
| Bebas Neue | SIL OFL 1.1 | metin repoda (`OFL-bebasneue.txt`) |
| Bricolage Grotesque | SIL OFL 1.1 | metin repoda (`OFL-bricolagegrotesque.txt`) |
| Bungee Shade | SIL OFL 1.1 | metin repoda (`OFL-bungeeshade.txt`) |

Impact fontu Windows ile gelir; uygulamayla dağıtılmaz.

## Python paketleri (`backend/requirements*.txt`)

Sürümler geliştirme ortamındaki kurulumdan alındı.

| Paket | Sürüm | Lisans | Durum |
|---|---|---|---|
| fastapi | 0.165.1 | MIT | paket bildirimi |
| uvicorn | 0.55.0 | BSD-3-Clause | paket bildirimi |
| python-multipart | 0.0.34 | Apache-2.0 | paket bildirimi |
| python-dotenv | 1.2.4 | BSD-3-Clause | paket bildirimi |
| pillow | 13.0.0 | MIT-CMU | paket bildirimi |
| opencv-python-headless | 4.14.0.94 | Apache-2.0 | paket bildirimi |
| onnxruntime | 1.32.0 | MIT | paket bildirimi |
| onnx | 1.23.2 | Apache-2.0 | paket bildirimi |
| optuna | 5.1.0 | MIT | paket bildirimi |
| diffusers | 0.43.0 | Apache-2.0 | paket bildirimi |
| transformers | 5.26.0 | Apache-2.0 | paket bildirimi |
| accelerate | 1.16.0 | Apache-2.0 | paket bildirimi |
| safetensors | 0.8.0 | Apache-2.0 | paket bildirimi |
| torch (`setup_local_ai.py` kurar) | 2.15.0 | BSD-3-Clause ve birkaç izin verici lisansın birleşimi | paket bildirimi |
| numpy | 2.5.5 | BSD-3-Clause ve birkaç izin verici lisans | paket bildirimi |
| sentencepiece (`setup_local_ai.py` kurar) | 0.2.3 | Apache-2.0 | paket bildirimi |
| pytest (yalnızca test) | 9.2.0 | MIT | paket bildirimi |
| httpx (yalnızca test) | 0.29.0 | BSD-3-Clause | paket bildirimi |

## Modeller

Model ağırlıklarının lisansı, onları çalıştıran kodun lisansından ayrıdır.

### Yüz ve fotoğraf modelleri (`backend/models/`, ilk kullanımda indirilir, SHA-256 ile denetlenir)

| Dosya | Ne yapar | Lisans | Durum |
|---|---|---|---|
| face_detection_yunet_2023mar.onnx | Yüz bulma (YuNet, OpenCV Zoo) | MIT | metin repoda (`backend/models/face_detection_yunet.LICENSE`) |
| human_segmentation_pphumanseg_2023mar.onnx | Kişi maskesi (PP-HumanSeg) | Apache-2.0 | metin repoda (`backend/models/human_segmentation_pphumanseg.LICENSE`) |
| realesr-general-x4v3.pth | Netleştirme (Real-ESRGAN) | BSD-3-Clause | metin repoda (`backend/models/realesr-general-x4v3.LICENSE`) |
| inswapper_128_fp16.onnx | Yüz uyarlama (InsightFace) | Yalnızca ticari olmayan kullanım | beyan, doğrulanmalı; **dikkat** |
| arcface_w600k_r50.onnx | Kimlik okuma (InsightFace ArcFace) | Yalnızca ticari olmayan kullanım | beyan, doğrulanmalı; **dikkat** |
| bisenet_resnet_34.onnx | Yüz bölgeleri (BiSeNet, CelebAMask-HQ ile eğitilmiş) | Yalnızca ticari olmayan kullanım | beyan, doğrulanmalı; **dikkat** |
| xseg_1.onnx | Yüzü kapatan şeyler (DeepFaceLab XSeg) | GPL-3.0 | beyan, doğrulanmalı; **dikkat** |
| 2dfan4.onnx | 68 yüz noktası (FAN, face-alignment) | BSD-3-Clause (kod) | beyan, doğrulanmalı (ağırlığın kendi lisansı görülmedi) |
| face_recognition_sface_2021dec.onnx | İkinci benzerlik ölçümü (SFace, OpenCV Zoo) | Apache-2.0 | beyan, doğrulanmalı |
| lama_fp32.onnx | Silme (LaMa, Carve/LaMa-ONNX) | LaMa kodu Apache-2.0 olarak bilinir; ONNX deposunun lisansı görülmedi | beyan, doğrulanmalı |

İlk beş "dikkat" satırındaki modeller FaceFusion'ın model deposundan (github.com/facefusion/facefusion-assets) indirilir. Bu deponun lisansı, modellerin kendi lisansının yerini tutmaz.

### Yerel yapay zekâ modelleri (Hugging Face, `setup_local_ai.py` ile kurulur)

| Model | Ne yapar | Lisans | Durum |
|---|---|---|---|
| stabilityai/sd-turbo | Görsel üretimi (6 GB altı kartlar ve işlemci) | Stability AI'nin kendi lisansı | beyan, doğrulanmalı; **dikkat** (ticari kullanım koşulları) |
| stabilityai/sdxl-turbo | Görsel üretimi (6 GB ve üstü kartlar) | Stability AI'nin kendi lisansı | beyan, doğrulanmalı; **dikkat** (ticari kullanım koşulları) |
| Lykon/absolute-reality-1.6525-inpainting | Doldurma | CreativeML OpenRAIL-M | beyan, doğrulanmalı (kullanım kısıtları içerir) |
| Uminosachi/realisticVisionV51_v51VAE-inpainting | Doldurma (yedek) | CreativeML OpenRAIL-M | beyan, doğrulanmalı (kullanım kısıtları içerir) |
| sd-legacy/stable-diffusion-inpainting | Doldurma (yedek) | CreativeML OpenRAIL-M | beyan, doğrulanmalı (kullanım kısıtları içerir) |
| stable-diffusion-v1-5/stable-diffusion-inpainting | Doldurma (yedek) | CreativeML OpenRAIL-M | beyan, doğrulanmalı (kullanım kısıtları içerir) |
| timbrooks/instruct-pix2pix | Yazıyla düzenleme | Model sayfasında yazan lisans | beyan, doğrulanmalı |
| lllyasviel/control_v11p_sd15_canny | Kenarlara göre çizim | Model sayfasında yazan lisans | beyan, doğrulanmalı |
| lllyasviel/control_v11p_sd15_openpose | Duruşa göre çizim | Model sayfasında yazan lisans | beyan, doğrulanmalı |
| h94/IP-Adapter-FaceID (ip-adapter-faceid_sd15.bin) | Kimliği koruyarak üretim | Yalnızca ticari olmayan kullanım (InsightFace kimliğine dayanır) | beyan, doğrulanmalı; **dikkat** |
| Helsinki-NLP/opus-mt-tr-en | Türkçe → İngilizce çeviri | CC BY 4.0 | beyan, doğrulanmalı (atıf gerekir) |
| alphaedge-ai/multilingual-e5-small-tur-32768 | İsteğin anlamını bulma | MIT | beyan, doğrulanmalı |

## Uygulamanın kendi kodu ve ürettiği araçlar

- Meme Atölyesi'nin `backend/` ve `src/meme-app/` altındaki kendi kodu bu projenindir; miniPaint tabanı MIT'dir.
- Beynin ürettiği ve senin kaydettiğin araçlar ile tarifler `tools.json` ve `recipes.json` içinde tutulur. Her kayıt kaynağını ve lisans durumunu taşır (`store.py`). Başkasının kodu ancak lisans adı ve bağlantısıyla doğrulanmışsa çalıştırılır.
