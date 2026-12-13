# 11 — Nihai 3 Hibrit Model Mimarisi (LLM-Dışı, `256×256` & Colab Uyumlu)

> **Ne anlatıyor:** DeepShield projesinde karar kılınan **3 LLM-dışı hibrit model mimarisinin** her birini ayrıntılı teknik özellikleriyle, **neden farklı eğitim rejimleriyle (`Donmuş/LoRA` vs. `Full Fine-Tuning` vs. `Spektral İnce Ayar`)** eğitildiklerini, ortak veri giriş sözleşmesini (`[B, 3, 256, 256]`) ve PyTorch / Google Colab uygulama taslaklarını tanımlar.

---

## Tek cümlede

Aynı **`256×256` eşitlenmiş veri kümesinden** beslenen bu 3 hibrit model (**`DINOv3 ViT-B/16 + SRM/FFT`**, **`ConvNeXt-Small + SRM + DCT + FFT`** ve **`SPAI` / alternatifi `SAFE`**) dil/metin modeli olmadan yalnızca piksel, yapısal yama ve frekans/kalıntı sinyallerini birleştirir ve üç farklı öğrenme stratejisini (*Donmuş/LoRA*, *Full Fine-Tuning*, *Spektral İnce Ayar*) aynı zeminde yarıştırır.

---

## 1. Üç Modelin Ortak Karşılaştırma ve Eğitim Matrisi

| # | Mimari | Omurga Nasıl Eğitilir? | Frekans / Kalıntı Dalı (`SRM / DCT / FFT`) | Neden Bu Yöntem Seçildi? | Colab A100 / T4 Profili |
|---|---|---|---|---|---|
| **1** | **`DINOv3 ViT-B/16 + SRM/FFT`** *(2025–2026)* | **Donmuş (*Frozen*)** veya **LoRA** *(Tam fine-tune **yapılmaz**)* | Sabit `30× SRM` + `2B FFT` + **eğitilen** hafif CNN/MLP | `DINOv3` ağırlıklarının tamamını açmak 1,69B görsellik genel temsilini bozar ve modelin eğitimdeki üreticileri ezberlemesine (*overfitting*) yol açar. Önce dondurup sadece başlığı/frekans dalını eğitmek, sonra yalnızca **LoRA** (~%1–2 parametre) açmak OOD genellemesini korur. | **T4:** ~5–7 GB VRAM<br>**A100:** ~5–12 dk (1 seed) |
| **2** | **`ConvNeXt-Small + SRM + DCT + FFT`** *(2024–2025)* | **Tam İnce Ayar (*Full Fine-Tuning*)** *(Düşük `lr`, ör. `5e-5`–`1e-4`)* | Sabit `30× SRM` + `2B DCT` + `2B FFT` + **eğitilen** hafif dallar ve füzyon MLP | CNN tabakasının piksel/doku hatalarını öğrenmesi ve **Grad-CAM**'in gerçekten sahte bölgelere odaklanması için tüm ağırlıkların güncellenmesi gerekir. Ayrıca bunun Donmuş/LoRA modele karşı farkını ölçmek projenin ana bilimsel bulgusudur ([04](04-model-mi-egitecegiz-script-mi.md)). | **T4:** ~4–6 GB VRAM<br>**A100:** ~8–16 dk (1 seed) |
| **3** | **`SPAI` (CVPR 2025)** *(Alternatifi: `SAFE`, KDD 2025)* | **İnce Ayar (*Fine-Tuning*)** *(Hazır ön-eğitimli spektral ağırlıklar üzerine)* | Mimari içine gömülü spektral öğrenme ve dikkat katmanları | `SPAI`'ın kendi kendini denetlemeli spektral ön-eğitimi sıfırdan **yapılmaz** (çok uzun sürer). Resmi ön-eğitimli ağırlıklar yüklenip `Dataset 1` üzerinde fine-tune edilir (`SAFE` seçilirse ön-eğitimli `ResNet-50` üzerine fine-tune edilir). | **T4:** ~6–8 GB VRAM (`SAFE`: ~3 GB)<br>**A100:** ~8–18 dk (`SAFE`: ~4–9 dk) |

---

## 2. Ortak Veri Giriş Sözleşmesi (Veri Hazırlamadan Önce Sabitlenen Kurallar)

Üç modelin adil yarışabilmesi için hazırlayacağımız `Dataset 1` (Eğitim/Doğrulama) ve `Dataset 2` (Bağımsız Test) şu ortak formata uyacaktır:

1. **Çözünürlük:** Tüm görüntüler **`256 × 256`** piksel, `RGB` (3 kanal), EXIF/metadata temizlenmiş ve `Resize` yapılmadan (`Crop(256)` veya doğal `256×256`) hazırlanır.
2. **Sıkıştırma Simetrisi:** Gerçek ve yapay görüntüler ortak kalite standardında (temiz temel: `JPEG q=95, subsampling=0 (4:4:4)`) saklanır; eğitim sırasında istenirse çevrimiçi (`on-the-fly`) `JPEG QF ∈ [60, 95]` artırımı eklenir.
3. **Ham `[0, 1]` vs. Normalize Tensör Kuralı (Kritik!):**
   - `SRM`, `2B DCT` ve `2B FFT` dalları her zaman **ImageNet `mean/std` normalizasyonundan ÖNCE**, ham `[0, 1]` aralığındaki `[B, 3, 256, 256]` tensörü (veya parlaklık kanalı $Y$) üzerinde **GPU'da** hesaplanır.
   - Uzamsal/ViT omurgaları (`DINOv3`, `ConvNeXt-Small`, `SPAI`) ise aynı tensörün kendi `mean/std` değerleriyle normalize edilmiş kopyasını alır.
   - Böylece CPU veri yükleyici dar boğaza girmez ve frekans/kalıntı istatistikleri normalizasyonla bozulmaz.

---

## 3. Mimari 1: `DINOv3 ViT-B/16 + SRM/FFT` Hibrit Ağı

### 3.1 Teknik Kimlik ve Yapı

| Özellik | Değer |
|---|---|
| **Omurga Kimliği (`timm >= 1.0.20`)** | `vit_base_patch16_dinov3.lvd1689m` |
| **Parametre Sayısı** | Omurga: **~85.7M** • Frekans/SRM + Füzyon Başlığı: **< 1M** |
| **Girdi / Yama Boyutu** | `256 × 256` • `patch_size = 16` (`16 × 16 = 256` yama, RoPE) |
| **Omurga Çıkış Boyutu** | `768` |
| **Frekans / Kalıntı Dalı** | `30× SRM` sabit yüksek-geçiren filtreler → hafif CNN (`128` boyut) + `2B FFT` radyal güç spektrumu (`128` bin) → MLP (`128` boyut) |
| **Birleşik Füzyon Vektörü** | `768 + 128 + 128 = 1024` boyut → Sınıflandırma MLP (`2` sınıf: `Real / AI`) |
| **Lisans & Erişim** | **DINOv3 License** *(Hugging Face gated onay gerektirir)* |

### 3.2 Neden Bu Eğitim Rejimi? (2 Aşamalı Plan)
- **Aşama 1 — Donmuş (*Frozen*) Omurga + Eğitilen Frekans/Füzyon Başlığı:** `DINOv3` ağırlıkları tamamen dondurulur (`requires_grad = False`). Yalnızca `SRM` projeksiyon CNN'i, `FFT` MLP'si ve füzyon sınıflandırıcısı eğitilir. Hızlı taban çizgisi verir ve sıfır *overfitting* riski taşır.
- **Aşama 2 — `LoRA` + Eğitilen Frekans/Füzyon Başlığı:** `DINOv3` dikkat projeksiyonlarına düşük ranklı adaptör (`LoRA`, ör. `r=8, alpha=16`) eklenerek frekans dalıyla birlikte ince ayar yapılır. *Gram Anchoring* ile gelen yerel yama geometrisi korunurken sıkıştırma dayanıklılığı artar.

### 3.3 PyTorch Mimari İskeleti

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class DINOv3SRMFFTHybrid(nn.Module):
    def __init__(self, srm_kernels: torch.Tensor, freeze_backbone: bool = True, num_classes: int = 2):
        super().__init__()
        # 1. Dal: Self-Supervised DINOv3 ViT-B/16 (LLM/Metin yok)
        self.backbone = timm.create_model(
            "vit_base_patch16_dinov3.lvd1689m",
            pretrained=True,
            num_classes=0,
        )
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # 2a. Dal: Sabit 30x SRM yüksek-geçiren filtre bankası (eğitilmez)
        self.srm_conv = nn.Conv2d(3, 30, kernel_size=5, padding=2, bias=False)
        self.srm_conv.weight = nn.Parameter(srm_kernels, requires_grad=False)
        self.srm_head = nn.Sequential(
            nn.Conv2d(30, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        # 2b. Dal: 2B FFT Radyal Güç Spektrumu (256x256 için 128 bin) -> MLP
        self.fft_mlp = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        # 3. Füzyon Başlığı
        feat_dim = self.backbone.num_features + 128 + 128  # 768 + 128 + 128 = 1024
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x_raw_01: torch.Tensor, x_norm: torch.Tensor, fft_radial_128: torch.Tensor) -> torch.Tensor:
        dino_feat = F.normalize(self.backbone(x_norm), dim=-1)      # [B, 768]
        srm_feat = self.srm_head(self.srm_conv(x_raw_01))           # [B, 128]
        fft_feat = self.fft_mlp(fft_radial_128)                     # [B, 128]
        fused = torch.cat([dino_feat, srm_feat, fft_feat], dim=-1)  # [B, 1024]
        return self.classifier(fused)
```

---

## 4. Mimari 2: `ConvNeXt-Small + SRM + DCT + FFT` Çok-Dallı Hibrit

### 4.1 Teknik Kimlik ve Yapı

| Özellik | Değer |
|---|---|
| **Omurga Kimliği (`timm`)** | `convnext_small.dinov3_lvd1689m` *(~49.5M, DINOv3 SSL damıtmalı)*<br>veya gated onaysız: `convnext_small.fb_in22k_ft_in1k` *(~50.2M, MIT/Apache 2.0)*<br>*(Alternatif hafif omurga: `swinv2_tiny_window16_256`, ~28.3M)* |
| **Uzamsal Harita (`256×256`)** | `[B, 768, 8, 8]` → Global Average Pooling sonrası `768` boyut |
| **Adli Bilişim Dalları** | `30× SRM` CNN (`128` boyut) + `2B DCT` blok bant istatistikleri (`64` boyut) + `2B FFT` radyal profil (`64` boyut) |
| **Birleşik Füzyon Vektörü** | `768 + 128 + 64 + 64 = 1024` boyut → Sınıflandırma MLP (`2` sınıf) |
| **XAI / Grad-CAM Hedefi** | `[backbone.stages[-1].blocks[-1].norm]` (`[B, 768, 8, 8]` — `reshape_transform` gerekmez) |

### 4.2 Neden Bu Eğitim Rejimi? (`Full Fine-Tuning`)
- `ConvNeXt-Small`'un `7×7` derinlemesine (*depthwise*) evrişimleri, ImageNet ön-eğitiminde nesne sınırlarını öğrenmiştir; piksel düzeyindeki üretici hatalarını (cilt dokusu, saç sınırları, arka plan kopuklukları) öğrenebilmesi için **düşük öğrenme oranıyla (`AdamW`, `lr = 5e-5`–`1e-4`, `weight_decay = 1e-2`) tam ince ayar (*Full Fine-Tuning*)** uygulanır.
- Üç adli dal (`SRM`, `DCT`, `FFT`) sabit matematiksel dönüşüm katmanları olarak başlar; yalnızca projeksiyon başlıkları ve füzyon katmanı uzamsal omurgayla birlikte güncellenir.
- **Grad-CAM Rolü:** DeepShield arayüzü ve PDF adli raporunda görsel ısı haritası bu modelin uzamsal dalından (`stages[-1].blocks[-1].norm`) üretilir.

### 4.3 PyTorch Mimari ve Grad-CAM Taslağı

```python
import torch
import torch.nn as nn
import timm

class ConvNeXtForensicHybrid(nn.Module):
    def __init__(
        self,
        srm_kernels: torch.Tensor,
        backbone_name: str = "convnext_small.fb_in22k_ft_in1k",
        num_classes: int = 2,
    ):
        super().__init__()
        # 1. Dal: Saf 2B ConvNet (Full Fine-Tuning, Grad-CAM uyumlu)
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)

        # 2. Dal: Sabit 30x SRM yüksek-geçiren filtreler -> CNN
        self.srm_conv = nn.Conv2d(3, 30, kernel_size=5, padding=2, bias=False)
        self.srm_conv.weight = nn.Parameter(srm_kernels, requires_grad=False)
        self.srm_head = nn.Sequential(
            nn.Conv2d(30, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        # 3. Dal: 2B DCT blok bant özetleri -> MLP
        self.dct_mlp = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU())

        # 4. Dal: 2B FFT radyal güç spektrumu -> MLP
        self.fft_mlp = nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU())

        # Füzyon Başlığı
        in_dim = self.backbone.num_features + 128 + 64 + 64  # 768 + 128 + 64 + 64 = 1024
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(
        self,
        x_raw_01: torch.Tensor,
        x_norm: torch.Tensor,
        dct_feat_64: torch.Tensor,
        fft_radial_128: torch.Tensor,
    ) -> torch.Tensor:
        spatial_feat = self.backbone(x_norm)
        srm_feat = self.srm_head(self.srm_conv(x_raw_01))
        dct_feat = self.dct_mlp(dct_feat_64)
        fft_feat = self.fft_mlp(fft_radial_128)
        return self.classifier(torch.cat([spatial_feat, srm_feat, dct_feat, fft_feat], dim=-1))

# Grad-CAM hedef katmanı (uzamsal dal üzerinde):
# target_layers = [model.backbone.stages[-1].blocks[-1].norm]
```

---

## 5. Mimari 3: `SPAI` *(CVPR 2025)* ve Alternatifi `SAFE` *(KDD 2025)*

### 5.1 Teknik Kimlik ve Yapı

| Özellik | `SPAI` (Birincil — CVPR 2025) | `SAFE` (Ultra-Hafif Alternatif — KDD 2025) |
|---|---|---|
| **Resmî Depo** | `mever-team/spai` | `Ouxiang-Li/SAFE` |
| **Omurga** | `ViT-B/16` (**~86M** parametre) | `ResNet-50` (**~25M** parametre) |
| **Spektral / Hibrit Mekanizma** | **Masked Spectral Learning (MSL)** + **Spectral Context Attention (SCA)** + **Spectral Reconstruction Similarity (SRS)** | `Resize`'sız `256×256` rastgele kırpma + **yama maskeleme (*patch masking*)** + frekans-koruyucu dönüşümler |
| **Çözünürlük Desteği** | `256×256` ve her çözünürlük (yeniden boyutlandırmadan) | `256×256` (doğal kırpma ile) |
| **Colab T4 / A100** | T4: ~6–8 GB VRAM • A100: ~8–18 dk | T4: ~2,5–4 GB VRAM • A100: ~4–9 dk |

### 5.2 Nasıl Çalışır ve Nasıl Eğitilir?
1. **`SPAI` Eğitim Yaklaşımı:**
   - `SPAI`'ın temel gücü olan *Masked Spectral Learning* (gerçek görsellerin frekans bileşenlerini maskeleyip yeniden oluşturma ön-eğitimi) sıfırdan günlerce eğitilmez; bunun yerine **`mever-team/spai` ön-eğitimli spektral ağırlıkları** yüklenir.
   - Bu hazır ağırlıklar üzerine bizim eşitlenmiş `Dataset 1` (`256×256`) verimizle `Spectral Context Attention` ve sınıflandırma başlığı **düşük öğrenme oranıyla ince ayar (*Fine-Tuning*)** edilir.
   - *Ek bilimsel deney avantajı:* `SPAI`'ın ön-eğitimli ağırlıkları hiç fine-tune edilmeden doğrudan `Dataset 2` üzerinde *zero-shot* ölçülüp, ardından `Dataset 1` ile fine-tune edildikten sonraki değişimi kıyaslanabilir.
2. **`SAFE` Alternatifi (Colab Süresi/Belleği Kısıtlıysa):**
   - `SPAI` kurulumunda veya Colab ücretsiz T4 zaman sınırında darboğaz yaşanması durumunda `Ouxiang-Li/SAFE` hattı doğrudan `Dataset 1` (`256×256`) üzerinde hafif `ResNet-50` ile çok hızlı fine-tune edilebilir.

---

## 6. Colab Ortak Eğitim Hiperparametre Başlangıç Ayarları

| Ayar | Mimari 1 (`DINOv3 + SRM/FFT`) | Mimari 2 (`ConvNeXt-Small + SRM/DCT/FFT`) | Mimari 3 (`SPAI` / `SAFE`) |
|---|---|---|---|
| **Optimizer** | `AdamW` | `AdamW` | `AdamW` |
| **Öğrenme Oranı (`lr`)** | Donmuş başlık: `1e-3`<br>LoRA + başlık: `1e-4` (LoRA) / `5e-4` (başlık) | `5e-5` (omurga) / `3e-4` (frekans dalları & başlık) | Resmi `SPAI` fine-tune `lr` (`~5e-5`–`1e-4`) |
| **Ağırlık Düşümü (`weight_decay`)** | `1e-2` | `1e-2` | `1e-2` |
| **LR Zamanlayıcı** | `CosineAnnealingLR` (+ `warmup`) | `CosineAnnealingLR` (+ `warmup`) | `CosineAnnealingLR` |
| **Hassasiyet (AMP)** | A100: `bf16` • T4: `fp16` | A100: `bf16` • T4: `fp16` | A100: `bf16` • T4: `fp16` |
| **Batch Size** | A100: `64–128` • T4: `16–32` | A100: `64–128` • T4: `16–32` | A100: `64` • T4: `16` |
| **Kayıp Fonksiyonu** | `CrossEntropyLoss` (label smoothing `0.05` opsiyonel) | `CrossEntropyLoss` | `CrossEntropyLoss` / resmi SPAI kaybı |
| **Tekrarlanabilirlik** | `3 seed` (`42, 123, 2026`), en iyi `val_AUROC` checkpoint'i Drive'a kaydedilir | `3 seed`, en iyi `val_AUROC` checkpoint'i Drive'a kaydedilir | `3 seed`, en iyi `val_AUROC` checkpoint'i Drive'a kaydedilir |

---

## 7. Sonraki Adım: Bu 3 Modeli Besleyecek Veri Kümesinin Hazırlanması

Bu mimariler netleştiği için bir sonraki aşama, [10](10-256x256-veri-kumesi-ve-3-model-mimarisi.md) belgesindeki kurallara göre **tüm 3 modelin aynı anda besleneceği ortak `256×256` veri paketini** üretmektir:
1. `Dataset 1` (`GenImage` 5 üretici + `ForenSynths ProGAN` — önerilen **`60.000` görüntü**) → `<256 px` eleme, `Crop(256×256)`, `JPEG q=95` eşitleme, pHash near-duplicate temizliği ve `Train/Val` grup bölmesi.
2. `Dataset 2` (`SynthBuster + RAISE-1k` ve `UniversalFakeDetect ≥256`) → `CenterCrop(256×256)` + `QF = 95 / 75 / 50` test paketleri.
3. Kör kısayol doğrulaması (yalnızca dosya boyutu ve ortalama renge bakan taban modelin `AUROC ≈ 0.50` vermesi).
