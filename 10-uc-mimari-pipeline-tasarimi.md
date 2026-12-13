# 10 — DeepShield İçin 2025+ Odaklı 3 Ayrı Mimari Pipeline Tasarımı

> **Ne anlatıyor:** DeepShield (genel AI-üretimli görsel tespiti) projesi için birbirinden farklı öğrenme paradigmalarına dayanan **3 ayrı uçtan uca pipeline** tanımlar. Her pipeline **2025 ve sonrası** (gerektiğinde 2024 sonu teknikleriyle desteklenen) modern mimarileri kullanır; adım adım ne yapılacağını, hangi veriyi/çıktıyı üreteceğini, ekip içi iş bölümünü ve son aşamada 3 pipeline'ın nasıl adil biçimde kıyaslanacağını açıklar.
> **İlişkili belgeler:** [01 — Çapraz-üretici matris](01-nerede-cokuyor-caprazuretici-matris.md) · [02 — Frekans hipotezi](02-frekans-analizi-hipotez-ve-dayaniklilik.md) · [07 — Veri kümeleri](07-veri-kumeleri-ve-guvenilirlik.md) · [07.1 — Yakın-kopya önleme](07.1-near-duplicate-ve-ozne-sizintisi.md) · [08 — Aday model havuzu](08-ai-model-secimi-ve-veri-isleme.md) · [09 — Değerlendirme metrikleri](09-degerlendirme-metrikleri.md)

---

## Tek cümlede

Üç farklı ekip üyesinin (veya üç paralel deney kolunun) adil bir bilimsel kıyaslama yapabilmesi için **aynı kısayolsuz veri ve değerlendirme omurgası** üzerinde çalışan, ancak temelde farklı üç görsel temsil paradigmasını test eden **3 modern (2025–2026) pipeline** kuruyoruz: **(1) Çok-Kipli Ara-Katman / Birleşik Temel Model Hattı**, **(2) Öz-Denetlemeli Yapısal Geometri ve Bozulma Dayanıklılığı Hattı**, **(3) Saf Uzamsal Modern ConvNet + Hibrit Frekans/Kırpma Hattı**.

---

## 1. Büyük Resim: 3 Pipeline Nasıl Konumlanır?

Projenin temel amacı yalnızca tek bir modelden yüksek skor almak değil, **farklı mimari paradigmaların eğitimde görmediği yeni üreticiler (OOD) ve sosyal medya bozulmaları karşısında nasıl davrandığını karşılaştırmaktır**. Bu nedenle 3 pipeline birbirinin kopyası olmamalıdır:

| Pipeline | Mimari Paradigma | Çekirdek 2025+ Modeller | Ne Öğrenmeye Odaklanır? | Temel Araştırma Sorusu |
|---|---|---|---|---|
| **Pipeline 1** | **Çok-Kipli Anlamsal & Birleşik Temel Model** *(Donmuş özellik $\to$ Ara-katman $\to$ LoRA)* | **`SigLIP 2`** (Şub 2025), **`PE-Core`** (Nis 2025) veya **`C-RADIOv4`** (Oca 2026) | Görsel–metin / çok-öğretmenli üst düzey anlamsal uzay | *"Dil-görsel veya çok-öğretmenli temel modeller hiç görmediği üreticilere (FLUX, Midjourney vb.) ne kadar sıfır-atış geneller?"* |
| **Pipeline 2** | **Öz-Denetlemeli Yapısal Geometri & Bozulma Dayanıklılığı** *(SSL + Temsil Hizalama)* | **`DINOv3 ViT`** (Ağu 2025) + `DINO-Detect` / `ARA` fikirleri | Metinden bağımsız nesne geometrisi, yama sürekliliği ve bulanıklık/JPEG dayanıklılığı | *"Metin önyargısı olmadan piksel/yama tutarlılığını koruyan DINOv3, sıkıştırma ve bulanıklık altında anlamsal modellere üstün gelir mi?"* |
| **Pipeline 3** | **Saf Uzamsal Modern ConvNet + Hibrit Frekans/Kırpma** *(Uçtan uca İnce Ayar + Gerçek XAI)* | **`DINOv3 ConvNeXt`** (Ağu 2025) veya **`MambaOut`** (CVPR 2025) / **`OverLoCK`** (Şub 2025) + **`SAFE`** (KDD 2025) / **`AIDE`** (ICLR 2025) DCT-SRM + `2B FFT` | Yerel konvolüsyonel doku izleri + yama bazlı yüksek-frekans/gürültü artifaktları | *"Saf 2B konvolüsyonel ince ayar + frekans sinyalleri yerel izleri yakalarken gerçekten OOD üreticilere geneller mi, yoksa kısayola mı düşer?"* |

> [!IMPORTANT]
> **Kıyaslama Şartı (Elma ile Elma Kuralı):** Üç pipeline aynı problemi çözen üç rakip/tamamlayıcı yaklaşım olduğu için **veri indirme, temizleme, sıkıştırma eşitleme, train/val/test bölünmesi ve değerlendirme scripti %100 ortak olmalıdır.** Model veya özellik çıkarıcı değişebilir; ancak test kümesi ve bölme kimlikleri (`split_manifest.csv`) üç pipeline için milimetrik olarak aynı kalmalıdır.

---

## 2. Ortak Zemin (Aşama 0): Tüm 3 Pipeline'ın Paylaştığı Sabit Hat

Herhangi bir pipeline eğitimine geçilmeden önce ekip olarak ortak bir `data/` ve `eval/` altyapısı kurulur:

1. **Ortak Veri Havuzu ([07](07-veri-kumeleri-ve-guvenilirlik.md)):**
   - **Eğitim & Matris Çekirdeği:** `GenImage` içinden seçilen 3–4 farklı üreticiden (ör. SD v1.5, Midjourney, ADM, BigGAN) üretici başına dengeli alt örneklem + `OpenFake` (2025) güncel sosyal medya örnekleri.
   - **Bağımsız Ticari/Güncel Dış Test (OOD):** `SynthBuster` (`DALL·E 3`, `Firefly`, `Midjourney v5`, `SDXL`) + ortak gerçek fotoğraf eşleniği + Colab'da üretilmiş kısayolsuz yerel `SDXL / FLUX` kontrol grubu.
2. **Ortak Kısayol Önleme ve Bölme ([07.1](07.1-near-duplicate-ve-ozne-sizintisi.md)):**
   - **Format & EXIF temizliği:** `ImageOps.exif_transpose`, `RGB` dönüşümü, tüm meta verilerin temizlenmesi.
   - **4 Katmanlı Sızıntı Temizliği:** `SHA-256` (tam kopya) $\to$ algısal hash / `pHash` $\to$ gömme benzerliği $\to$ aynı `source_image_id` / `prompt_id` gruplama $\to$ **`StratifiedGroupKFold` / `GroupShuffleSplit`**.
   - **Sıkıştırma & Boyut Eşitleme:** Tüm temiz eğitim/test setlerinde gerçek ve sahte sınıflar aynı çözünürlük bandına ve eşitlenmiş JPEG kalitesine getirilir.
   - **Kör Kısayol Sanity Check:** Basit bir istatistiksel model yalnızca dosya boyutu / renk ortalamasına bakarak `AUROC ≈ 0.50` veriyorsa hat temizdir; yüksek veriyorsa eğitim başlatılmaz.
3. **Ortak Değerlendirme ve Kalibrasyon Motoru ([09](09-degerlendirme-metrikleri.md)):**
   - Her pipeline sonunda aynı `evaluate.py` modülüne tahmini olasılıkları (`y_prob`) ve logitleri (`z`) verir.
   - Üretilen zorunlu çıktılar: `N×N` çapraz-üretici matrisi (`AUROC`, `AP`, `TPR@FPR=%1`, `EER`), bozulma eğrileri (`JPEG q=90/70/50/30`, `Resize 0.5x/0.25x`, `Gaussian Blur`, sosyal medya zinciri), 3 tohum (`seed`) ile `mean ± std`, IID Temperature Scaling sonrası `ECE`/`Brier` değişimi ve modeller arası **DeLong testi**.

---

## 3. Pipeline 1 — Çok-Kipli Ara-Katman & Çok-Öğretmenli Temel Model Hattı

### 3.1 Bu Pipeline Ne Yapar ve Neyi Kanıtlar?
Büyük veri kümelerinde görsel kavramları zaten öğrenmiş ön-eğitimli temel modellerin ağırlıklarını tamamen baştan eğitmeden, **donmuş temsiller**, **ara katman birleştirme** ve **hafif LoRA uyarlaması** kullanarak eğitimde hiç görülmemiş AI üreticilerine karşı en yüksek OOD genellemeyi yakalamayı hedefler.

### 3.2 Kullanılan 2025+ Mimariler

Burada iki güçlü 2025–2026 seçeneğinden biri seçilir (veya ikisi kendi içinde kıyaslanır):

| Rol | Birincil Seçenek (Saf 2025 Çok-Kipli İkili) | Alternatif Seçenek (Tek Birleşik 2026 Omurga) |
|---|---|---|
| **Ana Omurga** | **`SigLIP 2`** *(Google DeepMind, Şub 2025, `arXiv:2502.14786`)*<br>`timm`: `vit_base_patch16_siglip_384.v2_webli` (~93.2M) veya `vit_large_patch16_siglip_384.v2_webli` (~303M)<br>**Lisans:** Apache 2.0 / CC-BY 4.0 | **`C-RADIOv4-SO400M`** *(NVIDIA, Oca 2026, `arXiv:2601.17237`)*<br>`HF`: `nvidia/C-RADIOv4-SO400M` (~412M–431M)<br>*İçinde **SigLIP2 + DINOv3 + SAM3** öğretmenlerini tek modelde birleştirir.*<br>**Lisans:** NVIDIA Open Model License |
| **Ara-Katman / İkinci Kol** | **`PE-Core`** *(Meta FAIR, Nis 2025, `arXiv:2504.13181`)*<br>`timm`: `vit_pe_core_base_patch16_224.fb` (~90M) veya `vit_pe_core_large_patch14_336.fb` (~320M)<br>**Lisans:** Apache 2.0 | *(C-RADIOv4 zaten 3 öğretmeni birleştirdiği için ek omurga gerekmez; doğrudan `summary` + `spatial_features` çıkışları kullanılır.)* |
| **Adaptasyon Tekniği** | Ara Transformer bloklarından öznitelik füzyonu (*RINE* ECCV 2024 fikri) + seçili dikkat katmanlarına **LoRA** | Donmuş çok-öğretmenli özellikler üzerine **Linear / MLP Başlık** + opsiyonel **LoRA** |

*(Not: Klasik kıyaslama satırı istenirse yalnızca 1 referans koşusunda eski `CLIP ViT-L/14 (2021)` sonucu eklenir; ana pipeline omurgaları tamamen 2025–2026 modelleridir.)*

### 3.3 Pipeline 1'de Adım Adım Ne Yapılacak?

```text
[Eşitlenmiş Görüntü (Crop / Doğal Çözünürlük)]
        │
        ▼
[Adım 1: Ön-İşleme Kontrolü]
  • Varsayılan model Resize yerine kısa kenar hizalama + eğitimde RandomCrop / testte CenterCrop
  • SigLIP 2 (384×384) veya PE-Core (336×336) / C-RADIOv4 uyumlu normalizasyon
        │
        ▼
[Adım 2: Aşama-1 — Sıfır-Eğitim / Donmuş Özellik Tabanı]
  • Omurga ağırlıkları %100 dondurulur (gradient yok, VRAM ~2-4 GB)
  • İki temsil çıkarılır:
      (a) Son katman embedding'i
      (b) Ara Transformer bloklarından (ör. PE-Core'un orta-son blokları) alınan gömüler + öğrenilebilir ağırlıklı füzyon
  • Üstüne yalnızca L2-düzenli Logistic Regression / 1 katmanlı Linear Head eğitilir
        │
        ▼
[Adım 3: Aşama-2 — Bozulma Farkındalıklı LoRA İnce Ayarı]
  • Eğitim akışına rastgele JPEG (QF ∈ [50, 95]), ölçekleme ve hafif bulanıklık artırımı eklenir
  • Yalnızca Q/K/V dikkat projeksiyonlarına LoRA (rank r=8 veya r=16) takılır
  • Amaç: Donmuş modelin yüksek OOD başarımını bozmadan sıkıştırma dayanıklılığını yukarı çekmek
        │
        ▼
[Adım 4: Kalibrasyon, XAI ve Çıktı]
  • IID doğrulama setinde Temperature Scaling (T) fit edilir; OOD'deki ECE kayması ölçülür
  • XAI: Son blok yama-token benzerlik haritası / Attention Rollout (+ veya Grad-CAM reshape_transform)
  • Çıktı: N×N AUROC matrisi, Bozulma matrisi, 3 tohum mean±std, .safetensors/.pt LoRA ağırlığı
```

### 3.4 Donanım, Güçlü Yanlar ve Dikkat Noktaları
- **VRAM / Hız:** Donmuş aşamada **4–6 GB VRAM** yeterlidir (özellikler diske `.npy`/`.pt` olarak önbelleklenirse sınıflandırıcı dakikalar içinde CPU'da bile eğitilir). LoRA aşamasında `Base`/`Large` modelleri `bf16/fp16` ile **8–16 GB (Colab T4/L4 veya RTX 3060/4060)** üzerinde rahat çalışır.
- **Avantajı:** Üretici parmak izine aşırı uyum riski en düşük hattır; görmediği üreticilerde (OOD) genellikle en istikrarlı tabanı verir.
- **Riski:** Anlamsal ViT'ler sahne içeriğine duyarlı olduğundan eğitimdeki prompt/konu dağılımı gerçek ve sahte sınıflar arasında dengeli değilse kısayol öğrenebilir; yerel 2B Grad-CAM haritası ConvNet kadar keskin olmaz.

---

## 4. Pipeline 2 — Öz-Denetlemeli Yapısal Geometri & Dayanıklılık Hattı (`DINOv3`)

### 4.1 Bu Pipeline Ne Yapar ve Neyi Kanıtlar?
Metin açıklamaları veya dil eşleştirmesi görmeden, yalnızca görsel dünyadan kendi kendine öğrenmiş **self-supervised (SSL)** temsillerin yapay görsellerdeki **nesne geometrisi, kenar tutarlılığı, gölge/perspektif mantığı ve yerel yama bozukluklarını** nasıl yakaladığını ölçer. Ek olarak bulanıklık ve ağır sıkıştırma altında temsil kararlılığını koruma (*DINO-Detect* / *ARA* yaklaşımları) üzerine odaklanır.

### 4.2 Kullanılan 2025+ Mimariler

| Rol | Seçilen 2025–2026 Model | Teknik Kimlik & Lisans | Neden Seçildi? |
|---|---|---|---|
| **Ana Görsel SSL Omurgası** | **`DINOv3 ViT`** *(Meta AI, Ağu 2025, `arXiv:2508.10104`)* | `timm >= 1.0.20`: `vit_base_patch16_dinov3.lvd1689m` (~85.7M) veya `vit_large_patch16_dinov3.lvd1689m` (~300M)<br>**Lisans:** DINOv3 License *(ticari açık; HF gated onay gerekir)* | *Gram Anchoring* mekanizması sayesinde yama (patch) düzeyindeki yoğun öznitelikler bozulmaz; DINOv2'nin yerini alan en güncel 2025 SSL standardıdır. |
| **Dayanıklılık & Adaptasyon Yöntemi** | **`DINO-Detect`** *(Kas 2025, `arXiv:2511.12511`)* ve **`ARA`** *(Ağu 2026, `arXiv:2608.15196`)* yöntem katmanı | Özel eğitim kaybı / adaptasyon protokolü (temel model DINOv3 üzerinde) | Hareket bulanıklığı ve ağır JPEG gibi yüksek-frekans izini silen durumlarda DINOv3'ün geometrik tutarlılığını korur ve LoRA sırasında temsillerin çökmesini önler. |

### 4.3 Pipeline 2'de Adım Adım Ne Yapılacak?

```text
[Eşitlenmiş Görüntü]
        │
        ▼
[Adım 1: Çok-Ölçekli Yama + CLS Temsili Çıkarma]
  • Görüntüden yalnızca global [CLS] token'ı değil, uzamsal yama (patch) token'larının
    istatistikleri (mean + max/std pooling veya çok-ölçekli yerel kırpma yamaları) alınır.
        │
        ▼
[Adım 2: Temiz ↔ Bozulmuş Temsil Hizalama (DINO-Detect Mantığı)]
  • Eğitim sırasında her görüntünün temiz hâli ile bozulmuş (JPEG q=50–80, Gaussian blur)
    türevi paralel işlenir.
  • Donmuş DINOv3 öğretmeni referans alınarak (çapa düzenlileştirme — ARA mantığı),
    hafif adaptör / LoRA başlığının bozulma altında aynı öznitelik uzayında kalması zorlanır.
        │
        ▼
[Adım 3: Değerlendirme & Dayanıklılık Testi]
  • Özellikle "Bozulma Matrisi"nde (JPEG q=30, Blur σ=1, Sosyal Medya zinciri) Pipeline 1
    ve Pipeline 3 ile kafa kafaya AUROC ve TPR@FPR=%1 kıyaslaması yapılır.
```

### 4.4 Donanım, Güçlü Yanlar ve Dikkat Noktaları
- **VRAM / Hız:** `DINOv3 ViT-B` (~85.7M) donmuş/LoRA modunda **6–10 GB VRAM** içinde çok rahat çalışır.
- **Avantajı:** Yüksek frekansların yok olduğu (WhatsApp/Instagram'da yeniden sıkıştırılmış veya hafif bulanık) görsellerde frekans dedektörleri çökerken yapısal SSL temsilleri ayakta kalma eğilimindedir.
- **Riski & Dikkat:** Meta'nın `DINOv3` ağırlıkları Hugging Face'te **gated onay** ister (ekibin proje başında HF erişim onayını alması ve eğitim ortamına token eklemesi gerekir). Ayrıca `DINOv3 License` ticari kullanıma açık olsa da askeri/ITAR kısıtı içerir.

---

## 5. Pipeline 3 — Saf Uzamsal Modern ConvNet + Hibrit Frekans/Kırpma Hattı

### 5.1 Bu Pipeline Ne Yapar ve Neyi Kanıtlar?
Büyük ViT temelli Pipeline 1 ve Pipeline 2'ye karşı şu soruyu test eder: **Yerel konvolüsyonel önyargıyı koruyan modern 2025 saf ConvNet mimarileri, yeniden boyutlandırmasız kırpma (`SAFE`) ve açık frekans/gürültü filtreleri (`AIDE` DCT/SRM + `2B FFT`) ile birleştirildiğinde daha hafif bir modelle ne kadar genelleme ve ne kadar keskin Grad-CAM açıklanabilirliği sağlar?**

### 5.2 Kullanılan 2025+ Mimariler

| Rol | Birincil 2025 Seçeneği | Alternatif 2025 / Gated-Olmayan Seçenek | Lisans & Grad-CAM Durumu |
|---|---|---|---|
| **Ana Uzamsal ConvNet Omurgası** | **`MambaOut`** *(CVPR 2025)*<br>`timm`: `mambaout_tiny` (~26.55M) / `mambaout_small` (~48.5M)<br>*Özel `mamba_ssm` CUDA derlemesi olmadan Gated CNN blokları kullanır.* | **`DINOv3 ConvNeXt`** *(Ağu 2025, `arXiv:2508.10104`)*: `convnext_small.dinov3_lvd1689m` (~49.5M)<br>veya **`OverLoCK-T/S`** *(Şub 2025, CVPR 2025 Oral, `arXiv:2502.20087`)*<br>*(HF gated onaysız 2024 yedeği: **`RDNet`** ECCV 2024, `timm`: `rdnet_small`)* | **MambaOut / OverLoCK / RDNet:** **Apache 2.0**<br>**DINOv3 ConvNeXt:** DINOv3 License<br>✅ Hepsi saf 2B `[B, C, H, W]` özellik haritasıyla doğrudan **`pytorch-grad-cam`** uyumludur. |
| **Ön-İşleme & Kırpma Stratejisi** | **`SAFE`** yaklaşımı *(KDD 2025, `arXiv:2408.06741`)* | Görseli küçültüp (`Resize`) yüksek frekansları ezmek yerine **doğal çözünürlükten `RandomCrop` / `CenterCrop`** + yama düzeyi doku koruma | Ön-işleme disiplini (koda gömülür) |
| **Frekans & Gürültü Dalı** | **`AIDE`** hibrit yaklaşımı *(ICLR 2025, `arXiv:2406.19435`)* esinli **DCT + SRM** dalı + **`2B FFT` kontrol tabanı** | Görüntü yamalarından yüksek/düşük frekanslı DCT yamaları seçimi + 30 sabit SRM yüksek-geçiren gürültü filtresi + sıfır GPU'lu `2B FFT Radyal Güç Spektrumu + Lojistik Regresyon` | `AIDE` kodu **MIT Lisansı** (`H1–H3` frekans hipotezlerini doğrudan sınar) |

### 5.3 Pipeline 3'te Adım Adım Ne Yapılacak?

```text
[Ham / Eşitlenmiş Görüntü]
        │
        ├───────────────────────────────────────┐
        ▼                                       ▼
[Kontrol Tabanı: 2B FFT (CPU)]        [Adım 1: SAFE Tarzı Kırpma Ön-İşlemesi]
  • Gri ton -> 2D FFT -> Azimutal       • ASLA doğrudan Resize yapılmaz!
    radyal güç spektrumu                • Eğitim: RandomCrop (256×256 veya 384×384)
  • Logistic Regression (H1-H3 tabanı)  • Test: CenterCrop / Çoklu Kırpma Ortalaması
                                                │
                         ┌──────────────────────┴──────────────────────┐
                         ▼                                             ▼
           [Dal 3A: Uzamsal ConvNet Omurgası]            [Dal 3B: Düşük-Seviye DCT/SRM Dalı]
             • MambaOut-Tiny/Small veya                    • AIDE yaklaşımıyla yama-bazlı DCT skorlama
               DINOv3 ConvNeXt-Small                       • En yüksek & en düşük frekanslı yamalar
             • Katman-bazlı kademeli ince ayar               SRM yüksek-geçiren gürültü filtresinden geçirilir
             • Son [B, C, H, W] katmanı Grad-CAM için açık  • Hafif konvolüsyonel kodlayıcı ile özetlenir
                         │                                             │
                         └──────────────────────┬──────────────────────┘
                                                ▼
                          [Adım 2: Çift-Dallı Füzyon & Ablasyon Koşuları]
                            • Sadece Dal 3A vs. Sadece Dal 3B vs. (3A + 3B Birleşik)
                            • Test-anı JPEG q=90->30 altında hangi dalın önce çöktüğü ölçülür
                                                │
                                                ▼
                          [Adım 3: Saf Grad-CAM XAI & ONNX/INT8 Dağıtım]
                            • ConvNeXt / MambaOut son evrişim katmanından doğrudan Grad-CAM
                            • Kısayol teşhisi (arka plan / filigran odaklanması kontrolü)
                            • Torch -> ONNX FP32 -> ONNX INT8 export; Latency (ms), MB ve ΔAUROC raporu
```

### 5.4 Donanım, Güçlü Yanlar ve Dikkat Noktaları
- **VRAM / Hız:** `MambaOut-Tiny` (~26.5M) ve `DINOv3 ConvNeXt-Tiny/Small` (~28M–50M) **4–8 GB VRAM** ile bile `batch_size=16/32` ve `AMP (bf16/fp16)` altında rahat eğitilir. Çıkarım aşamasında `ONNX INT8` ile CPU'da milisaniye seviyesine inen **en hafif ve ürüne en yakın pipeline** budur.
- **Avantajı:**
  1. [02. belgedeki](02-frekans-analizi-hipotez-ve-dayaniklilik.md) **H1–H4** hipotezlerini (piksel vs. frekans vs. hibrit; JPEG altında çöküş hızı) doğrudan deneysel tabloya döker.
  2. Saf 2B özellik haritası (`[B, C, H, W]`) kullandığı için ViT'lerdeki token yeniden şekillendirme karmaşası olmadan **en tutarlı Grad-CAM ısı haritalarını** üretir.
  3. Ara yüz ve PDF ön değerlendirme raporu demosu için en düşük gecikmeli (`Latency`) adaydır.
- **Riski & Dikkat:** Tüm ağırlıkları uçtan uca ince ayar yapmak (*full fine-tuning*), donmuş modellere göre **eğitildiği üreticiye aşırı uyum (overfitting)** riskini artırır. Bunu önlemek için mutlaka erken durdurma (*early stopping*), ağırlık çürümesi (*weight decay*), düşük öğrenme oranı (*backbone lr* başlık *lr*'sinin 1/10'u) ve JPEG/blur veri artırımı uygulanmalıdır.

---

## 6. 3 Pipeline'ın Kıyaslanması, Ekip İş Bölümü ve Final Entegrasyonu

### 6.1 Üç Kişilik Ekip / Üç Paralel Kol İçin İş Bölümü Önerisi

Arkadaşlarınla farklı mimariler geliştirip sonunda kıyaslayacağınız senaryoda iş bölümü şöyle kurulabilir:

| Görev Alanı | Sorumluluk | Üreteceği Ana Çıktı |
|---|---|---|
| **Ortak Aşama 0 (İlk Haftalar — Hep Birlikte)** | Veri indirme, `pHash`/gömme sızıntı temizliği, JPEG eşitleme, tek `split_manifest.csv` ve ortak `evaluate.py` + `corruptions.py` betikleri | `data_processed/`, `splits/`, ortak metrik/matris/DeLong motoru |
| **Geliştirici A $\to$ Pipeline 1** | `SigLIP 2` / `PE-Core` veya `C-RADIOv4` ile donmuş $\to$ ara-katman $\to$ LoRA hattı | `results/pipeline1/` (OOD Genelleme Şampiyonu Adayı) |
| **Geliştirici B $\to$ Pipeline 2** | `DINOv3 ViT` (+ bozulma hizalama) | `results/pipeline2/` (Bozulma Dayanıklılığı Lideri) |
| **Geliştirici C $\to$ Pipeline 3** | `MambaOut` / `DINOv3 ConvNeXt` + `SAFE` kırpma + `AIDE` DCT/SRM + `2B FFT` + Grad-CAM + ONNX INT8 | `results/pipeline3/` (Frekans/XAI + Hız/Dağıtım Lideri) |

### 6.2 Final Kıyaslama Tablosu (Ana Sonuç Karşılaştırması)

Tüm koşular aynı test seti ve 3 farklı tohum (`seed ∈ {42, 123, 2025}`) üzerinden tamamlandığında yan yana şu ana karşılaştırma çıkarılır:

1. **IID vs. OOD Genelleme Tablosu:** Aynı üreticide (`IID`) üç pipeline da %95+ `AUROC` alırken, görmediği üreticilere (`FLUX`, `Midjourney`, `GAN`) geçildiğinde hangisi ne kadar ayakta kalıyor?
2. **Bozulma Dayanıklılığı Eğrisi (`Üretici × Bozulma`):** `JPEG q=90/70/50/30`, `Resize 0.5x`, `Blur`, `Sosyal Medya Zinciri` altında hangi pipeline en geç çöküyor? *(Öngörü: Hibrit DCT/FFT dalı `q=50`'de hızla düşerken, Pipeline 1 ve 2'nin daha dirençli kalması beklenir — bunu ölçümle doğrulayacağız.)*
3. **İstatistiksel Anlamlılık (`DeLong p-değeri`):** İki pipeline arasındaki `AUROC` farkı gerçekten anlamlı mı (`p < 0.05`) yoksa 3 tohum gürültüsü içinde mi?
4. **Kalibrasyon (`ECE`, `Brier`) & Operasyonel Maliyet (`TPR@FPR=%1`, `Latency ms`, `MB`):** "Pipeline 1 OOD'de 4 puan daha yüksek `AUROC` aldı ama Pipeline 3 CPU'da 6× daha hızlı ve net Grad-CAM ısı haritası üretiyor" gibi mühendislik ödünleşimleri (*trade-off*).

### 6.3 Bonus: Final Demoda 3 Pipeline'ın Birleşimi (Opsiyonel Geç Füzyon)
Üç pipeline kıyaslandıktan sonra final web arayüzü / PDF ön-değerlendirme raporunda tek bir kazanan seçilebileceği gibi, **iki tamamlayıcı sinyalin geç füzyonu (late fusion)** da sunulabilir:
- **Şüphe Skoru ve Kalibrasyon:** OOD genellemesi ve bozulma dayanıklılığı en yüksek çıkan **Pipeline 1 veya 2** ana skor üreticisi olarak kullanılır; ikisinin kalibre edilmiş olasılıklarının doğrulama setinde ağırlıklı birleştirilmesi ayrıca ölçülür.
- **Açıklanabilirlik (XAI) & Sinyal Tanısı:** **Pipeline 3** üzerinden `Grad-CAM` ısı haritası ve `2B FFT` radyal spektrum farkı grafiği raporlanır; kullanıcının yüklediği görselin sıkıştırma geçmişi düşükse arayüz güvenilirlik düşüşü uyarısı verir.

---

## 7. Kullanılan 2025+ Mimarilerin Özet Referans Listesi

Bu belgede önerilen modeller ve teknikler [08 — Model Mimarisi Seçenekleri](08-ai-model-secimi-ve-veri-isleme.md) belgesinde doğrulanmış kaynaklara dayanır:

1. **SigLIP 2** *(Google DeepMind, Şub 2025)* — `arXiv:2502.14786` · `Apache 2.0` / `CC-BY 4.0`
2. **PE-Core (Perception Encoder)** *(Meta FAIR, Nis 2025)* — `arXiv:2504.13181` · `Apache 2.0`
3. **C-RADIOv4** *(NVIDIA Research, Oca 2026)* — `arXiv:2601.17237` · `NVIDIA Open Model License`
4. **DINOv3 (ViT & ConvNeXt)** *(Meta AI, Ağu 2025)* — `arXiv:2508.10104` · `DINOv3 License`
5. **DINO-Detect** *(Kas 2025)* — `arXiv:2511.12511` · **ARA** *(Ağu 2026)* — `arXiv:2608.15196`
6. **MambaOut** *(CVPR 2025)* — `timm` · `Apache 2.0`
7. **OverLoCK** *(Şub 2025, CVPR 2025 Oral)* — `arXiv:2502.20087` · `Apache 2.0`
8. **AIDE** *(ICLR 2025)* — `arXiv:2406.19435` (`MIT` kod) · **SAFE** *(KDD 2025)* — `arXiv:2408.06741`
9. *Yedek/destekleyici 2024 teknikleri:* **RINE** *(ECCV 2024)* · **RDNet** *(ECCV 2024)*
