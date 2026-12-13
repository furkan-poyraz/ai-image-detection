# 10 — Tek Boyutlu İki Ayrı Veri Kümesi ve LLM-Dışı 3 Güncel Hibrit Mimari (Colab Rehberi)

> **Ne anlatıyor:** DeepShield projesinde **eğitim ve test için aynı veri kümesinden bölme (*train-test split*) yapılmadan** kullanılacak iki tamamen ayrı, tüm gerçek/sahte görselleri birebir aynı boyutta olan veri kümesini ve **aynı veri kümesiyle Google Colab GPU üzerinde eğitilebilen, LLM/VLM içermeyen 3 güncel hibrit mimariyi** ayrıntılı biçimde açıklar.

---

## Tek cümlede

Veri sızıntısı ve çözünürlük/format kısayollarını önlemek için **eğitim/doğrulama (`Dataset 1`)** ile **bağımsız test (`Dataset 2`)** birbirinden tamamen farklı kaynaklardan seçilip **aynı tek boyuta (`256×256` ana öneri veya `512×512` alternatif)** eşitlenir; ardından LLM/metin kulesi olmayan **`DINOv3 ViT-B/16 + SRM/FFT`**, **`ConvNeXt-Small (veya SwinV2-Tiny) + SRM + DCT + FFT`** ve **`SPAI` (CVPR 2025, alternatifi `SAFE`)** hibrit mimarileri Google Colab GPU'da aynı veri üzerinde eğitilip çapraz-veri-kümesi (OOD) olarak sınanır.

---

## 1. Veri Kümeleri: Ayrı Eğitim & Ayrı Test Mimarisi

Önceki belgelerde ([01](01-nerede-cokuyor-caprazuretici-matris.md), [07](07-veri-kumeleri-ve-guvenilirlik.md), [07.1](07.1-near-duplicate-ve-ozne-sizintisi.md)) açıklandığı üzere, aynı veri kümesinden ayrılan bir test kümesi yalnızca **üretici parmak izi ve kaynak ezberini** ölçer. Gerçek genellemeyi ölçmek için **iki tamamen ayrı veri kümesi** gerekir ve her ikisinin içindeki tüm gerçek/AI görsellerin boyutları **birebir aynı** olmalıdır.

---

### 1.1 Ana Öneri: `256×256` Tek Boyutlu İkili (Colab T4 / L4 İçin En Dengeli Kurulum)

#### Neden `256×256`?
- **Donanım ve hız:** `512×512`'ye kıyasla Colab GPU belleğinde (VRAM) aktivasyon tüketimini **~4 kat düşürür**; T4 (16 GB) üzerinde daha büyük parti boyutu (*batch size*) ve daha hızlı eğitim sağlar.
- **Mimari hizalama:** `256` sayısı hem `16` (`256/16 = 16`) hem `32` (`256/32 = 8`) ile tam bölündüğünden ViT (`patch16`), SwinV2 (`window16`) ve ConvNeXt modellerine `Resize` yapılmadan doğrudan girer.
- **Doğal üretim uyumu:** Literatürdeki `ADM`, `GLIDE`, `VQDM` ve `ProGAN` gibi temel üreticilerin birçoğu zaten doğal olarak `256×256` çıkış üretir.

---

#### Dataset 1 (Eğitim + Doğrulama — Yalnızca Train / Val)

Bu veri kümesi **yalnızca eğitim ve hiperparametre/eşik seçimi (validation)** için kullanılır; son test buradan yapılmaz. İki tamamlayıcı kaynaktan oluşur:

1. **`GenImage` (`ADM`, `GLIDE`, `VQDM`, `SD v1.5`, `Midjourney` — `BigGAN 128×128` hariç) + `Unbiased GenImage` Protokolü**
   - **Nedir?** NeurIPS 2023'te yayımlanan `GenImage` veri kümesi ImageNet'in 1.000 sınıfını temel alan gerçek fotoğraflar ile 8 farklı üreticiden çıkan yapay görüntü çiftlerini içerir.
   - **Neden seçildi ve nasıl temizlenir?**
     - İçindeki `ADM`, `GLIDE` ve `VQDM` alt kümeleri **doğal `256×256`** çözünürlüktedir. `SD v1.5` (`512×512`) ve `Midjourney` (`1024×1024`) ise güncel difüzyon çeşitliliğini sağlar.
     - **`BigGAN` (`128×128`) mutlaka çıkarılır**; çünkü `128×128`'i `256×256`'ya büyütmek (*upscale*) yapay interpolasyon izi ekler ve modelin kolayca kısayol öğrenmesine neden olur.
     - *Fake or JPEG?* (ECCV 2024 Workshops) çalışmasının `Unbiased GenImage` (`gendetection/UnbiasedGenImage`) protokolü uygulanır: kısa kenarı `<256 px` olan tüm görseller elenir, kalanlardan **`Resize` yapılmadan `RandomCrop(256×256)` / `CenterCrop(256×256)`** alınır ve gerçek/sahte sınıflar aynı JPEG kalite faktörüne (`QF`) eşitlenir.
   - **Erişim & Lisans:** `GenImage-Dataset/GenImage` (GitHub) veya `andrew-zhu/genimage-dataset` (Hugging Face) üzerinden yalnızca seçilen üretici alt kümeleri indirilebilir (**CC BY-NC-SA 4.0**).
2. **`ForenSynths` / CNNSpot `ProGAN` Alt Kümesi (`256×256`)** *(GAN Kolu Takviyesi)*
   - **Nedir?** Wang et al. (CVPR 2020) tarafından oluşturulan; LSUN veri kümesindeki gerçek fotoğraflara karşılık 20 nesne kategorisinde (veya standart 4 kategoride: *car, cat, chair, horse*) **ProGAN** ile üretilmiş sahte görsellerden oluşur.
   - **Neden eklendi?** Tüm gerçek ve sahte görüntüleri zaten **doğal `256×256`** pikseldir. GenImage difüzyon ağırlıklı olduğu için eğitim havuzuna klasik bir **GAN ailesi** katarak modelin tek bir üretici ailesine kilitlenmesini önler.
   - **Erişim:** `vohoaidanh/ADOF` veya `SMSD75/SynthScope` GitHub depolarındaki çalışma bağlantıları üzerinden erişilebilir.

> **Dataset 1 Sonuç Yapısı:** Tüm gerçek ve AI görselleri birebir **`256×256` RGB**, aynı JPEG kalite geçmişine sahip ve pHash yakın-kopya temizliği ([07.1](07.1-near-duplicate-ve-ozne-sizintisi.md)) uygulanmış şekilde `%85 Train / %15 Val` olarak ayrılır.

---

#### Dataset 2 (Tamamen Ayrı Test Veri Kümesi — Sıfır *Train-Test Split*)

Modelin hiç görmediği üreticiler, farklı gerçek fotoğraf kaynakları ve ticari araçlar üzerinde sınanması için iki ayrı test seçeneği (veya ikisi birlikte) kullanılır:

1. **Seçenek A — `UniversalFakeDetect` (UFD) Test Seti *(Ojha et al., CVPR 2023)***
   - **Nedir?** `WisconsinAIVision/UniversalFakeDetect` deposunda `0_real` / `1_fake` klasör yapısıyla sunulan, toplam **~19 GB** boyutunda ve **19 farklı üretici** içeren standart çapraz-üretici test paketidir.
   - **İçerdiği üreticiler:** ProGAN, StyleGAN, StyleGAN2, CycleGAN, StarGAN, GauGAN, BigGAN, LDM, Guided Diffusion, GLIDE, DALL·E vb.
   - **Neden ayrı test için uygun?** Eğitimdeki üretici ve gerçek kaynak dağılımından bağımsız geniş bir **GAN + klasik Difüzyon** çeşitliliği sunar; alt kümelerinin büyük çoğunluğu **doğal `256×256`** boyutundadır. `<256 px` örnekler elenip tümüne `CenterCrop(256×256)` + ortak JPEG QF uygulanarak doğrudan test edilir.
2. **Seçenek B — `SynthBuster + RAISE-1k` *(Bammey, 2023)***
   - **Nedir?** Zenodo üzerinden (`10.5281/zenodo.10066460`, **~12,4 GB**, **CC-BY-4.0**, form onayı gerektirmez) doğrudan indirilebilen; **9 modern/ticari metinden-görüntüye modelden** 1.000'er adet olmak üzere toplam **9.000 sahte görüntü** içeren test kümesidir.
   - **İçerdiği üreticiler:** `DALL·E 2`, `DALL·E 3`, `Adobe Firefly`, `Midjourney v5`, `SDXL`, `SD 1.3`, `SD 1.4`, `SD 2`, `GLIDE`.
   - **Gerçek eşleniği (`RAISE-1k`):** SynthBuster yalnızca sentetik görselleri içerir; promptların türetildiği **1.000 adet ham fotoğraf (`RAISE-1k`)** ayrıca indirilip gerçek sınıf olarak yanına konur.
   - **Neden altın standart testtir?** SynthBuster görselleri **hiçbir ön-sıkıştırma veya yeniden boyutlandırma uygulanmamış temiz PNG** olarak gelir. Gerçek (`RAISE-1k`) ve sahte (`SynthBuster`) görüntülerin tamamına **`CenterCrop(256×256)`** yapılıp ardından kontrollü sıkıştırma (`JPEG QF = 95`, `75`, `50`) uygulanarak hem eğitimde hiç görülmemiş ticari üreticilerdeki (`DALL·E 3`, `Firefly`, `SDXL`) başarı hem de sıkıştırma altındaki çöküş ölçülür.

---

### 1.2 Alternatif Hazır İkili: `512×512` Tek Boyutlu Kurulum

Daha yüksek çözünürlükte hazır paketler tercih edilirse (Colab'da L4/A100 veya küçük parti boyutlu T4 ile):

- **Dataset 1 (Eğitim + Doğrulama — `512×512`):**
  - **`CommunityForensics-Small` (CVPR 2025):** Hugging Face'te `OwensLab/CommunityForensics-Small` (~556K görsel, ~278 GB, **CC-BY-NC-SA 4.0**). 4.803 farklı üretici içerir; metadata üzerinden `512×512` görseller filtrelenip alt örneklem olarak çekilebilir.
  - *Veya* **`GenImage` `512×512` Alt Kümeleri:** `SD v1.4`, `SD v1.5` ve `Wukong` alt kümeleri (doğal `512×512`) + `≥512×512` gerçek ImageNet görüntüleri (`CenterCrop(512×512)`).
- **Dataset 2 (Ayrı Test — Hazır `512×512`):**
  - **`HybridForensicsNet — Real and Fake AI-Generated (512px)` (Kaggle):** Tamamı standartlaştırılmış **`512×512`** çözünürlükte **5.000 gerçek** (FFHQ + MS COCO) ve **5.000 sahte** (GAN + LDM) toplam **10.000 görüntü** içerir. Doğrudan `Real/` ve `Fake/` klasörleriyle gelir; ek kırpma gerektirmeden ayrı test olarak kullanılabilir.

### 1.3 Özet Karşılaştırma Tablosu

| Paket | Dataset 1 (Eğitim + Val) | Dataset 2 (Bağımsız Test) | Ortak Boyut | *Train-Test Split* | Colab Uyumu |
|---|---|---|---|---|---|
| **Ana Öneri (`256×256`)** | `GenImage (ADM, GLIDE, VQDM, SD1.5, MJ)` + `ForenSynths ProGAN` (`Unbiased` eşitlemeli) | **Seçenek A:** `UniversalFakeDetect` (19 üretici)<br>**Seçenek B:** `SynthBuster + RAISE-1k` (`DALL·E 3`, `Firefly`, `SDXL`, `MJ v5`) | **`256×256`** | **Yok** (bambaşka veri kümeleri) | **Çok Yüksek** (T4 16 GB'da hızlı) |
| **Alternatif (`512×512`)** | `CommunityForensics-Small (512px)` veya `GenImage (SD1.4, SD1.5, Wukong)` | `HybridForensicsNet (512px)` (Kaggle, 10K görsel) | **`512×512`** | **Yok** (bambaşka veri kümeleri) | **Orta** (T4'te daha küçük *batch size* gerekir) |

### 1.4 Veri Kümelerinde Toplam Sayılar ve Ne Kadar Kullanmalıyız?

#### A) Orijinal / Resmî Toplam Görüntü Sayıları

| Veri Kümesi | Rol | Gerçek (Real) | Sahte (AI) | Toplam Görüntü | Not |
|---|---|---:|---:|---:|---|
| **GenImage (Tamamı — 8 üretici)** | Eğitim havuzu | 1.331.167 | 1.350.000 | **2.681.167** | `1.281.167` train + `50.000` val gerçek (ImageNet-1K); `1.300.000` train + `50.000` val sahte. |
| ↳ *Seçilen 5 üretici (`ADM, GLIDE, VQDM, SD1.5, MJ`)* | `Dataset 1` çekirdeği | ~830.000 | ~840.000 | **~1.670.000** | Üretici başına `~160K–162K` train + `~6K` val sahte (ve eşlenik gerçek); `BigGAN 128×128` hariç. |
| **ForenSynths `ProGAN` (20 sınıf / 4 sınıf)** | `Dataset 1` GAN takviyesi | 360.000 / 72.000 | 360.000 / 72.000 | **720.000 / 144.000** | Tam 20 sınıf (sınıf başı 18K+18K) veya standart 4 sınıf (*car, cat, chair, horse*). |
| **CommunityForensics-Small** *(Alt. 512)* | `Dataset 1` (512px) | 278.000 | 278.000 | **~557.000** | 4.803 üreticiden oluşur; `512×512` filtrelendiğinde bu toplamın ilgili alt kümesi alınır. |
| **UniversalFakeDetect (UFD)** | `Dataset 2` (Test A) | ~40.677 | ~48.676 | **89.353** | 19 üretici alt kümesi toplamı (GitHub test arşivinde bazı difüzyon kümeleri `1.000+1.000` ölçeklidir). |
| **SynthBuster + RAISE-1k** | `Dataset 2` (Test B) | 1.000 | 9.000 | **10.000** | 9 modern/ticari üretici × `1.000` sahte + `1.000` gerçek (`RAISE-1k`). |
| **HybridForensicsNet (`512px`)** *(Alt. 512)* | `Dataset 2` (Test 512) | 5.000 | 5.000 | **10.000** | Kaggle; FFHQ + MS COCO gerçek, GAN + LDM sahte, tamamı hazır `512×512`. |

#### B) 3 Mimari İçin Ne Kadar Kullanmalıyız? (Colab GPU Tatlı Noktası)

Üç mimarinin adil biçimde kıyaslanabilmesi için **hepsi birebir aynı eğitim ve test veri miktarıyla** çalıştırılmalıdır.

- **`Dataset 1` (Eğitim + Doğrulama — `256×256`) İçin Önerilen Ölçekler:**

| Ölçek Düzeyi | Üretici Başına (6 Üretici*) | Toplam `Dataset 1` | Bölme (`Train / Val`, %85 / %15) | Disk (`256×256 JPEG q=95`) | Kullanım Amacı |
|---|---|---|---|---|---|
| **1. Hızlı Prototip (İlk Kontrol)** | `1.500` sahte + `1.500` gerçek | **18.000** | `15.300 / 2.700` | ~0,7–1 GB | Kodu, kısayol testini (`AUROC ≈ 0.50`) ve Colab T4 hızını doğrulamak |
| **2. Önerilen Ana Ölçek (Tez/Proje)** | **`5.000` sahte + `5.000` gerçek** | **60.000** | **`51.000 / 9.000`** | **~2–3 GB** | **3 mimariyi tam eğitip (`3 seed`) raporlamak için en ideal nokta** |
| **3. Geniş Ölçek (Colab Pro L4/A100)** | `10.000` sahte + `10.000` gerçek | **120.000** | `102.000 / 18.000` | ~4–5 GB | Ekstra GPU bütçesi varsa; üstünde getiri azalır, oturum kopma riski artar |

*\*6 üretici = `GenImage`'den 5 model (`ADM`, `GLIDE`, `VQDM`, `SD v1.5`, `Midjourney`) + `ForenSynths ProGAN` (`256×256`). Gerçekler aynı kaynak dengesinde (`25.000` ImageNet + `5.000` LSUN) eşlenir. (`512×512` alternatifi seçilirse Colab T4 süresi için `24.000–36.000` görüntü ile başlamak daha pratiktir.)*

- **Neden `60.000` görüntü bu 3 mimari için ideal?**
  1. **`ConvNeXt-Small` (~50M param — Full Fine-Tuning):** Tam ince ayarda `<10.000` görüntüde erken ezberleme riski yüksektir; `51.000` eğitim görseli aşırı uyumu önler.
  2. **`DINOv3 ViT-B/16 + SRM/FFT` (LoRA) ve `SPAI` / `SAFE`:** Ön-eğitimli temsilleri bozmadan LoRA/spektral başlıkları yakınsatmak için fazlasıyla yeterlidir ve Colab T4'te makul sürede tamamlanır.
  3. **Disk ve I/O avantajı:** `256×256 JPEG q=95` formatında `60.000` görüntü ~2–3 GB yer kapladığı için ücretsiz Google Drive'a sığar ve Colab diske dakikalar içinde kopyalanır.

- **`Dataset 2` (Ayrı Test Seti) İçin Ne Kadar Kullanılmalı?**
  - Test aşamasında yalnızca çıkarım (*inference*, gradyan yok) yapıldığı için hız çok yüksektir; bu nedenle **test setlerinin tamamını** (`≥256 px` şartını sağlayanların hepsini) kullanmak en güvenilir ölçümü verir:
    - **`SynthBuster + RAISE-1k`:** Tamamı (**10.000 görüntü**: `9.000` sahte + `1.000` gerçek). *(9:1 dengesizlik nedeniyle `Accuracy` yerine `AUROC`, `AP`, `TPR@FPR=%1` ve `EER` raporlanır.)*
    - **`UniversalFakeDetect (UFD)`:** `<256 px` elendikten sonra kalan **tüm görüntüler** (yaklaşık **25.000–40.000+** görüntü).
    - **`HybridForensicsNet (512px)`** *(512 alternatifi)*: Tamamı (**10.000 görüntü**: `5.000` gerçek + `5.000` sahte).

---

## 2. Colab GPU Uyumlu, LLM-Dışı 3 Güncel Hibrit Mimari

> [!IMPORTANT]
> **Neden LLM/VLM değil?** `CLIP`, `SigLIP` veya çok-kipli büyük dil modelleri (`FakeVLM` vb.) metin-görüntü eşleştirmesi veya dil üretimi kullanır. Buradaki 3 mimarinin **hiçbirinde dil modeli veya metin kodlayıcı yoktur**. Tamamı **saf görsel yapı + frekans/adli kalıntı sinyallerini** birleştiren **hibrit** ağlardır ve **aynı tek-boyutlu (`256×256` veya `512×512`) veri kümesi üzerinde** Colab GPU'da eğitilebilir.

---

### 2.1 Mimari 1: `DINOv3 ViT-B/16 + SRM/FFT` Hibrit Ağı (2025–2026)

#### Nedir ve nasıl çalışır?
Bu mimari, **kendi kendini denetlemeli (self-supervised) bir görsel temel model** ile **klasik adli bilişim kalıntı/frekans analizini** çift dallı (dual-branch) bir füzyon çatısında birleştirir:

```text
Girdi Görseli [B, 3, 256, 256]
   ├──► Dal 1 (Yapısal/Yama): DINOv3 ViT-B/16 (LoRA / Donmuş) ──► [B, 768] ──┐
   └──► Dal 2 (Adli Kalıntı & Frekans):                                      ├──► Concat + MLP ──► Real / AI
          ├─► 30× Sabit SRM Yüksek-Geçiren Filtreler ──► Hafif CNN ──► [B, 128] ┤
          └─► 2B FFT Radyal Güç Spektrumu (128 bin)  ──► MLP       ──► [B, 128] ┘
```

1. **Dal 1 — `DINOv3 ViT-B/16` (`timm`: `vit_base_patch16_dinov3.lvd1689m`, ~85.7M param):**
   - Meta AI'ın Ağustos 2025'te yayımladığı `DINOv3` (`arXiv:2508.10104`), 1,69 milyar kürasyonlu görsel (`LVD-1689M`) üzerinde metin etiketi olmadan eğitilmiştir.
   - **Kritik yenilik (*Gram Anchoring*):** Önceki ViT'lerde uzun eğitimde yama tokenlarının yerel geometrik tutarlılığı bozulabiliyordu. *Gram Anchoring*, yama düzeyindeki yoğun (*dense*) öznitelikleri koruyarak gerçek vs. yapay görüntü arasındaki yapısal sapmaları yakalar (*DINO-Detect* 2025 ve *ARA* 2026 literatür çizgisi).
   - `patch_size=16` ve RoPE konumsal kodlama sayesinde **`256×256`** (`16×16 = 256` yama) ve **`512×512`** (`32×32` yama) girdileri yeniden boyutlandırmadan doğrudan işler.
2. **Dal 2 — `SRM + 2B FFT` Adli Bilişim Dalı (<1M param):**
   - **30× SRM (Steganalysis Rich Models) Filtre Bankası:** Sabit (eğitilmeyen) 1., 2. ve 3. derece yüksek-geçiren piksel fark çekirdekleri görüntünün rengini ve nesne içeriğini silerek yalnızca mikroskobik gürültü kalıntılarını ve yukarı-örnekleme (*upsampling*) bozulmalarını bırakır.
   - **2B FFT Radyal Güç Spektrumu:** Görüntünün 2 boyutlu Fourier güç spektrumundan azimutal/radyal profil çıkararak doğal fotoğraflardaki düzgün $1/f^{\alpha}$ enerji düşüşünden olan sapmaları sayısallaştırır ([08.5](08.5-2d-fft-frekans-tabani.md)).
3. **Füzyon ve Eğitim:** `DINOv3` gövdesi ya tamamen dondurulur ya da yalnızca dikkat katmanlarına hafif **LoRA** uygulanır; frekans/SRM dalıyla birleştirilip MLP başlığı üzerinden ikili sınıflandırma (`Real` / `AI`) öğrenilir.

#### Colab GPU Profili
- **VRAM (AMP `fp16`/`bf16`):** Donmuş + Frekans dalı **~2–3 GB**; `LoRA` (`bs=16–32`) **~5–7 GB VRAM** (Ücretsiz Colab T4 16 GB üzerinde rahatlıkla çalışır).
- **Lisans / Erişim Notu:** **DINOv3 License** (ticari kullanıma açık, askeri/ITAR yasak; Hugging Face üzerinden tek seferlik *gated* erişim onayı gerektirir).

---

### 2.2 Mimari 2: `ConvNeXt-Small` (veya `SwinV2-Tiny-256`) `+ SRM + DCT + FFT` Çok-Dallı Hibrit (2024–2025)

#### Nedir ve nasıl çalışır?
Bu mimari, piksel ve yama dokusunu doğrudan ince ayar (*fine-tuning*) ile öğrenen **saf bir uzamsal omurgayı**, üç tamamlayıcı adli sinyal dalıyla (**SRM + DCT + FFT**) birleştiren çok-dallı (*multi-branch*) hibrit yapıdır (*AIDE* ICLR 2025 ve *Hybrid Spatial-Frequency* yaklaşımlarının LLM/CLIP'siz saf-görü uyarlaması):

```text
Girdi Görseli [B, 3, 256, 256]
   ├──► Dal 1 (Uzamsal Doku + XAI): ConvNeXt-Small (veya SwinV2-Tiny-256) ──► [B, 768, 8, 8] ──► GAP ──► [B, 768] ──┐
   ├──► Dal 2 (Piksel Kalıntısı):    30× SRM High-Pass Bank + Depthwise CNN ───────────────────────────► [B, 128] ──┼──► Fusion MLP ──► Real / AI
   ├──► Dal 3 (Blok Frekansı):       2B DCT (Bant Enerjileri & Spektral Merkez) ──────────────────────► [B, 64]  ──┤
   └──► Dal 4 (Küresel Spektrum):    2B FFT Radyal Profili ──────────────────────────────────────────────► [B, 64]  ──┘
                                       ▲
                        (Grad-CAM Isı Haritası [8×8] doğrudan Dal 1'den üretilir)
```

1. **Dal 1 — Uzamsal Omurga Seçenekleri:**
   - **Birincil Seçenek (`ConvNeXt-Small`, ~49.5–50.2M param):** `timm` kimliği `convnext_small.dinov3_lvd1689m` (DINOv3 SSL damıtmalı) veya gated onay istemeyen `convnext_small.fb_in22k_ft_in1k` (MIT / Apache 2.0). Klasik `3×3` yerine **`7×7` derinlemesine (depthwise) evrişimler** kullanır; komşu pikseller arasındaki doku kopukluklarını geniş yerel bağlamda yakalar. `256×256` girdide son katman **`[B, 768, 8, 8]`** uzamsal harita verir.
   - **Alternatif Seçenek (`SwinV2-Tiny-256`, ~28.3M param):** `timm` kimliği `swinv2_tiny_window16_256`. Eski `Swin-Tiny` sabit `224×224` zorunluluğuna sahipken **SwinV2**, `window16_256` yapılandırmasıyla doğrudan **`256×256`** girdiyi kaydırılmış pencere öz-dikkatiyle işler ve daha hafiftir.
2. **Dal 2, 3, 4 — Adli Bilişim Dalları (`SRM + DCT + FFT`):**
   - **SRM:** Piksel düzeyi manipülasyon ve yumuşatma izlerini yakalar.
   - **2B DCT:** `8×8` veya `32×32` bloklar üzerinde ayrık kosinüs dönüşümüyle yüksek/düşük frekans bant enerji oranlarını ve bloklama izlerini ölçer.
   - **2B FFT:** Küresel radyal güç spektrumuyla periyodik üretici ızgara izlerini (*checkerboard* / VAE izleri) yakalar.
3. **DeepShield XAI (Grad-CAM) Avantajı:**
   - `ConvNeXt-Small` uzamsal `[B, C, H, W]` formatını koruduğu için `pytorch-grad-cam` ile hiçbir `reshape_transform` dönüşümü olmadan doğrudan hedef katmandan (`model.stages[-1].blocks[-1].norm`) yüksek netlikte **Grad-CAM ısı haritası** üretir. Bu sayede arayüz ve PDF raporunda *"model görselin neresine bakarak sahte kararı verdi?"* sorusu doğrudan yanıtlanır.

#### Colab GPU Profili
- **VRAM (AMP açık):** `ConvNeXt-Small` + 3 adli dal ile tam ince ayar (*Full Fine-Tuning*, `bs=16–32`) **~4–6 GB VRAM** (`SwinV2-Tiny-256` ile daha da düşük). Ücretsiz T4 GPU'da son derece hızlıdır.

---

### 2.3 Mimari 3: `SPAI` — Spectral-Spatial Forensics Transformer *(CVPR 2025)* *(Alternatifi: `SAFE`, KDD 2025)*

#### Nedir ve nasıl çalışır?
İlk iki mimari genel amaçlı bir görüntü omurgasının yanına frekans dalları eklerken, **SPAI** (*Any-Resolution AI-Generated Image Detection by Spectral Learning*, MeVer Team, CVPR 2025 — `mever-team/spai`) doğrudan yapay görüntü tespiti için tasarlanmış uçtan uca bir **spektral-uzamsal hibrit Transformer** mimarisidir:

```text
Girdi Görseli [B, 3, H, W] (256×256 veya 512×512 — Resize yok)
   ├──► Düşük / Yüksek Frekans Spektral Ayrıştırma
   ├──► Masked Spectral Learning (MSL) ile Ön-Eğitimli ViT-B/16 Omurgası
   ├──► Spectral Context Attention (SCA) — Çözünürlükten Bağımsız Bağlam Dikkati
   └──► Spectral Reconstruction Similarity (SRS) + Sınıflandırma Başlığı ──► Real / AI
```

1. **Çekirdek Fikir (Sahteyi Ezberleme, Gerçeğin Spektrumunu Öğren):**
   - Klasik dedektörler belirli bir üreticinin hatasını ezberlediği için yeni bir üretici çıktığında çöker. SPAI bunun yerine kendi kendini denetlemeli **Masked Spectral Learning (MSL)** ile *"gerçek bir fotoğrafın düşük ve yüksek frekans spektrumu nasıl görünür?"* sorusunu öğrenir (frekans parçalarını maskeleyip yeniden oluşturma görevi).
2. **Spectral Reconstruction Similarity (SRS):**
   - Test edilen görüntünün spektral yapısı ile modelin öğrendiği gerçek görüntü spektral dağılımı arasındaki yeniden üretim ayrışmasını (*out-of-distribution* sapmasını) ölçer.
3. **Spectral Context Attention (SCA):**
   - Klasik ViT'lerin sabit çözünürlük kısıtını ortadan kaldırır; uzamsal bağlamı koruyarak hem `256×256` hem `512×512` görselleri yeniden boyutlandırmadan (*no resize*) işler.

#### Ultra-Hafif Colab Alternatifi: `SAFE` *(KDD 2025, `Ouxiang-Li/SAFE`)*
- Eğer Colab ücretsiz katmanında çok daha düşük VRAM (< 3 GB) ve çok hızlı deneme süresi istenirse `SPAI` yerine **SAFE** (*Improving Synthetic Image Detection Towards Generalization: An Image Transformation Perspective*, KDD 2025) kullanılabilir:
  - Hafif bir `ResNet-50` (~25M param) omurgası üzerinde `Resize`'ı tamamen kaldırıp **rastgele `256×256` kırpma + yama maskeleme (patch masking) + frekans-koruyucu dönüşümler** uygular; yüksek frekanslı yerel piksel korelasyonlarını koruyarak düşük maliyetle güçlü çapraz-üretici genelleme sağlar.

#### Colab GPU Profili
- **VRAM (AMP açık):** `SPAI (ViT-B/16, ~86M)` `bs=16` ile **~6–8 GB VRAM**; `SAFE (ResNet-50, ~25M)` **~2,5–4 GB VRAM** (ikisi de Colab T4 16 GB ve L4 24 GB için uygundur).

---

## 3. Üç Mimarinin Tek Tabloda Özeti (Aynı Veri Seti Üzerinde)

| Özellik | Mimari 1: `DINOv3 ViT-B/16 + SRM/FFT` | Mimari 2: `ConvNeXt-Small / SwinV2-Tiny + SRM/DCT/FFT` | Mimari 3: `SPAI` (CVPR 2025) *(Alt: `SAFE`, KDD 2025)* |
|---|---|---|---|
| **LLM / Metin Kulesi** | ❌ Yok (Self-Supervised Saf Görüntü) | ❌ Yok (Saf ConvNet / Window Attention) | ❌ Yok (Spektral-Uzamsal Saf Görüntü) |
| **Hibrit Yapı** | SSL ViT + Steganografi (`SRM`) + Fourier (`FFT`) | Uzamsal Omurga + `SRM` + `DCT` + `FFT` | `ViT-B/16` + Maskeli Spektral Öğrenme + Spektral Dikkat (`SCA`) |
| **Aynı `256×256` / `512×512` Veri Uyumu** | ✅ Doğal (`patch16` + RoPE) | ✅ Doğal (`ConvNeXt` veya `window16_256`) | ✅ Doğal (SCA her boyutu kayıpsız işler) |
| **Bilimsel Rolü** | Foundation SSL temsili + yüksek genelleme | Piksel/doku ince ayarı + **Grad-CAM (XAI)** | Amaca-özel spektral anomali tespiti (2025 SOTA) |
| **Eğitim Modu** | Donmuş / LoRA (`q_proj`, `v_proj`) + MLP | Tam İnce Ayar (*Full Fine-Tuning*) | Fine-Tuning / Hazır Spektral Çekirdek Adaptasyonu |
| **Colab T4 (16 GB) VRAM** | ~5–7 GB (LoRA, AMP) | ~4–6 GB (Full FT, AMP) | ~6–8 GB (`SPAI`) / ~3 GB (`SAFE`) |

---

## 4. Ortak Değerlendirme ve Doğrulama Protokolü

Üç modelin aynı zeminde adil biçimde kıyaslanması için ([09](09-degerlendirme-metrikleri.md)):

1. **Sıfır Test Sızıntısı:** Eğitim ve erken durdurma (*early stopping*) yalnızca **Dataset 1 (`Train/Val`)** üzerinde yapılır; modeller **Dataset 2 (`UFD` ve/veya `SynthBuster + RAISE-1k`, ya da `512px` ikilide `HybridForensicsNet`)** görüntülerini yalnızca son değerlendirmede görür.
2. **Ölçülen Metrikler:** Eşikten bağımsız `AUROC` ve `AP`, operasyonel `TPR@FPR=%1` (eşik Dataset 1 `Val` üzerinde sabitlenir) ve `EER`, kalibrasyon için `ECE`, ayrıca `JPEG QF = 95 → 75 → 50` bozulma eğrisi.
3. **Tekrarlanabilirlik:** Her model 3 farklı tohum (`seed`) ile eğitilip `ortalama ± standart sapma` raporlanır.
