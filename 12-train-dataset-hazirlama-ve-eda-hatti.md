# 12 — Eğitim Veri Kümesi (`Dataset 1`) Hazırlama, Veri Bilimi EDA ve Klasör Ağacı Rehberi

> **Ne anlatıyor:** Nihai 3 hibrit mimariyi ([11](11-nihai-3-hibrit-model-mimarisi.md)) besleyecek **`256×256` Eğitim + Doğrulama (`Dataset 1`)** veri kümesinin Google Colab üzerinde nasıl indirildiğini, üzerinde hangi **veri bilimi + adli bilişim (FFT/kalıntı)** kontrollerinin yapıldığını, kısayolların nasıl temizlendiğini ve verilerin saklanacağı **standart klasör ağaç yapısını** açıklar.
> **İlgili Colab Notebook:** [01_prepare_train_dataset.ipynb](../notebooks/01_prepare_train_dataset.ipynb)

---

## Tek cümlede

`01_prepare_train_dataset.ipynb` defteri; `GenImage` (5 üretici) ve `ForenSynths ProGAN` akışlarından dengeli örneklem çeker, bozuk/boş/`<256 px` verileri ayıklar, **2B FFT güç spektrumu ve yüksek-geçiren kalıntı haritalarıyla** AI izlerini inceler, tüm görselleri `Resize` yapmadan **`256×256 RGB JPEG q=95`** biçiminde eşitler, `SHA-256 + pHash` ile kopyaları temizleyip `StratifiedGroupKFold` ile sızıntısız **`train / val`** klasör ağacına ve hızlı `.tar` arşivine paketler.

---

## 1. Kapsam ve Kaynaklar (`Dataset 1` — Test Bölmesi YOK)

- **Güncellenmiş `ADM` Kaynağı:** `TheKernel01/Tiny-GenImage` (Parquet streaming, `generator=1` ADM sahte & `generator=0` Real) birincil kaynak olarak alınır; hedef sayı (`SAMPLES_PER_GEN_CLASS`) tamamlanmazsa otomatik olarak `nebula/GenImage-arrow` (`data/train/ADM` shard'ları) ve `lrzpellegrini/AI-GenBench-fake_part` (`ADM`) üzerinden tamamlanır.
- **Diğer GenImage Üreticileri:** `glide`, `vqdm`, `stable_diffusion_v_1_5` (`sd15`), `midjourney` doğrudan `nebula/GenImage-arrow` `.arrow` shard'larından (`data/train/<üretici>`) indirilir; hata olursa `Tiny-GenImage` fallback'i çalışır (`BigGAN 128×128` kural gereği hariç tutulur).
- **GAN Takviyesi (`sheng2004/CNNDetection-ProGan-4cls`):** Doğal `256×256` ProGAN gerçek/sahte örnekleri.
- **Hedef Ölçek (`SAMPLES_PER_GEN_CLASS`):**
  - Varsayılan ana ölçek: Üretici başına **`5.000` gerçek + `5.000` sahte** (6 kaynak çifti → **~60.000** görüntü hedefi; hızlı deneme için `500` veya `1.500` olarak değiştirilebilir).
  - Akış sırasında atlanan fazla/küçük görseller için `decode=False` kullanıldığından Colab RAM/CPU gereksiz yere harcanmaz; `ClassLabel.names` otomatik denetlenerek etiket tersliği (`0=real`, `1=fake`) önlenir.
- **Sıfır Test Sızıntısı:** Bu hatta **hiç `test/` klasörü oluşturulmaz**. Son test [10](10-256x256-veri-kumesi-ve-3-model-mimarisi.md) belgesindeki bağımsız `Dataset 2` (`UniversalFakeDetect` ve `SynthBuster + RAISE-1k`) üzerinde yapılacaktır.

---

## 2. Notebook'ta Uygulanan Veri Bilimi ve Adli Bilişim İşlemleri

Defter **19 adet tek-görevli saf Python kod hücresi** (`Hücre 1`–`Hücre 19`) hâlinde aşağıdaki sırayla çalışır:

### Hücre 1–4: Ortam, Klasör Ağacı ve Yardımcı Fonksiyonlar
- Gerekli paketler (`datasets`, `imagehash`, `scikit-learn`, `pyarrow`, `scipy`, `seaborn`) kurulur ve `SEED=42` sabitlenir.
- Google Drive bağlantısı kullanmadan doğrudan Colab yerel diski altında (`/content/deepshield_data/`) standart klasör ağacı oluşturulur.
- Dinamik Hugging Face sütun/etiket denetimi (`decode=False` + `ClassLabel.names` kontrolü), Laplacian netlik ve Shannon entropi yardımcıları tanımlanır.

### Hücre 5–6: Streaming İndirme + Veri Kalitesi / Null Filtreleme
Her örnek ham hâliyle indirilmeden önce 5 katı kalite süzgecinden geçirilir ve elenenler `drop_stats` sayacına yazılır:
1. **Null / Etiket Kontrolü:** Görsel sütunu `None` veya ikili etiket (`0`/`1`) dışıysa elenir.
2. **Bozuk / Yarım Dosya Kontrolü:** `ImageFile.LOAD_TRUNCATED_IMAGES = False` ile kesik/bozuk bayt akışları (`img.load()` hatası) elenir.
3. **Çözünürlük Sınırı (`< 256 px`):** `min(width, height) < 256` olan görseller **büyütülmeden (no upscale)** elenir.
4. **Boş / Tek Renk (*Blank/Flat*) Kontrolü:** `RGB` piksel standart sapması `std < 1.0` olan tek renkli/boş kareler düşürülür.
5. **Ön-EDA Ham Öznitelik Kaydı & Disk Koruması:** Tam çözünürlüklü ham görsel üzerinden orijinal format, renk modu, EXIF varlığı, boyut, kanal ortalamaları (`R/G/B`), **Laplacian netlik varyansı** ve **Shannon entropisi** `raw_eda_metadata.parquet` dosyasına işlenir; Colab disk taşmasını önlemek için diske yalnızca kayıpsız `256×256` PNG kırpma kaydedilir.
6. **Grafik 1 (`00_data_quality_filtering.png`):** Kaynak bazlı kabul edilen vs. elenen örnek sayıları ve eleme nedenleri (`null_or_corrupt`, `<256 px`, `blank_or_flat`) çubuk grafikle raporlanır.

### Hücre 7–8: Veri Bilimi EDA (Eşitleme Öncesi Kısayol Kanıtı)
- `source_pair × label` ve `orig_format × label` çapraz tabloları basılır (ham veride gerçeklerin ağırlıklı JPEG, sentetiklerin PNG/farklı boyut geldiği açıkça görülür).
- **Grafik 2 (`01_eda_distributions.png`):** 8 panelli EDA grafiği çizilir: kaynak dağılımı, ham format dağılımı, ham genişlik histogramı, en-boy oranı (`orig_aspect`), Laplacian netlik kutu grafiği, Shannon entropisi, kontrast (`RGB std`) ve `R/G/B` kanal ortalamaları.

### Hücre 9–12: Adli Bilişim, Rastgele 5+5 ve Genel Alçak/Yüksek Frekans Analizi
Rastgele seçilen Gerçek vs. Üretici (`ADM`, `GLIDE`, `VQDM`, `SD1.5`, `Midjourney`, `ProGAN`) örnekleri `256×256` kırpma üzerinde incelenir:
1. **Hücre 10 (`02_fft_and_ai_traces.png`):** Üretici başına 5 sütunlu karşılaştırma — **Orijinal + 2B Log Güç Spektrumu + Alçak Frekans ($r < 32$) + Yüksek Frekans ($r \ge 64$) + Yüksek-Geçiren Kalıntı**.
2. **Hücre 11 (`02b_random5_real_vs_ai_freq.png` & `02c_random5_radial_comparison.png`):** **Rastgele 5 Yapay Zeka vs. Rastgele 5 Gerçek** görselin yan yana Orijinal + Alçak Frekans + Yüksek Frekans + 2B FFT haritaları, 1B radyal spektrum eğrileri ve sayısal bant enerji tablosu.
3. **Hücre 12 (`03_radial_power_profiles.png` & `04_low_high_frequency_components.png`):** Dataset geneli 200'er örnek üzerinden üretici bazlı 1B profiller ve 5-panelli **Alçak & Yüksek Frekans Bileşenleri Özeti** (`Mean(AI) - Mean(Real)` 2B spektral fark haritası dahil).

### Hücre 13–14: `256×256` Eşitleme ve 3-Katmanlı Aynı-Sahne / Kopya Temizliği
1. **`Resize` olmadan eşitleme (Hücre 13):** `ImageOps.exif_transpose` → `RGB` → `CenterCrop(256×256)` → EXIF/chunk içermeyen temiz **`JPEG (quality=95, subsampling=0)`** kodlaması.
2. **Katman 1 (`SHA-256`, Hücre 13):** Bayt-bayt birebir tam kopyalar silinir.
3. **Katman 2 (`64-bit pHash` + `source_md5`, Hücre 14):** `Hamming distance <= 6` yakın-kopyalar ve ortak `source_md5` kayıtları çizgeye bağlanır.
4. **Katman 3 — Aynı Sahne / Farklı Açı Temizliği (`DINOv2 ViT-S/14`, Hücre 14):** `timm` üzerinden `vit_small_patch14_dinov2.lvd142m` gömmeleri çıkarılıp kosinüs benzerliği **`≥ 0.90`** olan farklı açılı aynı sahne/nesne çiftleri de çizgeye eklenir. Hem `0_real` hem `1_fake` içeren çapraz-sınıf gruplar silinir; kalan her aynı-sahne kümesinden **yalnızca 1 temsilci** bırakılıp fazlaları datasetten tamamen elenir.
5. **Grafik 6 (`05_dedup_and_equalization.png`):** Eşitleme öncesi vs. sonrası dosya boyutu dağılımı + aynı-sahne küme boyutları.

### Hücre 15: Sızıntısız `StratifiedGroupKFold` Bölmesi
- Rastgele `train_test_split` yerine `StratifiedGroupKFold(n_splits=7)` ile **`~%85.7 train / ~%14.3 val`** bölmesi oluşturulur.
- `assert len(train_groups & val_groups) == 0` ve `assert len(train_phash & val_phash) == 0` ile sızıntı sıfırlığı doğrulanır.
- **Grafik 7 (`06_split_balance.png`):** `Train` ve `Val` arasındaki sınıf ve üretici dengesi görselleştirilir.

### Hücre 16: Kör Kısayol Testi + İlk CPU 2B FFT Taban Skoru
- **Kör Kısayol Testi (*Blind Shortcut Check*):** Yalnızca `file_size_bytes`, `mean_r`, `mean_g`, `mean_b`, `std_rgb` özniteliklerine bakan `LogisticRegression` ve `RandomForest` modellerinin `val` üzerinde **`AUROC ≈ 0.50`** verdiği doğrulanır (dosya boyutu/renk sızıntısı kalmadığının kanıtı).
- **CPU `2B FFT` Taban Çizgisi:** Eşitlenmiş `256×256 JPEG q=95` dosyaları üzerinde 128-bin radyal güç spektrumu + `LogisticRegression` ile ilk referans `AUROC` ve `AP` ölçülerek AI izlerinin eşitleme sonrası korunduğu doğrulanır.
- **Grafik 8 (`07_shortcut_and_fft_roc.png`):** Kör kısayol ROC eğrileri vs. `2B FFT` ROC eğrisi + frekans katsayıları.

### Hücre 17–19: Paketleme, Arşivleme ve PyTorch Doğrulaması
- Görseller standart `ImageFolder` dizinlerine taşınır; `metadata.parquet`, `metadata.csv` ve `dataset_manifest.json` yazılır, geçici klasörler silinir.
- **Grafik 9 (`08_final_dataset_summary.png`):** Veri hattı aşamalarına göre görsel sayıları (aynı-sahne temizliği dahil) ve nihai `Dataset 1` üretici payları özetlenir.
- Tüm `train_256` yapısı **`/content/deepshield_data/train_256/train_256_pack.tar`** tek arşivine paketlenir ve tam klasör ağacı ekrana basılır.
- Son hücrede `torchvision.datasets.ImageFolder` + `DataLoader` ile `[B, 3, 256, 256]` tensör şekli, `[0, 1]` aralığı ve `{"0_real": 0, "1_fake": 1}` etiket eşlemesi doğrulanır; **Grafik 10 (`09_dataloader_batch_preview.png`)** ile modele girecek ilk batch'ten 16 görsel 4×4 ızgarada gözle denetlenir.

---

## 2.1 Kritik Tasarım Notu: JPEG vs. PNG Kısayolunu Kırarken AI İzleri Nasıl Korunuyor?

Ham `GenImage` verisinde gerçek fotoğraflar ağırlıklı **JPEG**, AI görselleri ise kayıpsız **PNG** gelir. Bu fark temizlenmezse modeller sahtelik izini değil *"PNG = AI, `8×8` JPEG blok izi var = Real"* kısayolunu ezberler ve gerçek dünyada WhatsApp/Instagram'dan geçmiş JPEG sahtelerde çöker.

| Önlem / Kontrol | Ne Yapar? | Neden Önemli? |
|---|---|---|
| **`Resize` yerine `CenterCrop(256)`** | `<256 px` görselleri eler, kalanları küçültmeden/büyütmeden kırpar | İnterpolasyon yüksek frekanslı AI ızgara ve piksel komşuluğu izlerini siler; kırpma bu izleri **olduğu gibi korur**. |
| **Ortak `JPEG quality=95` + EXIF temizliği** | Hem `0_real` hem `1_fake` sınıflarını aynı `JPEG` formatına ve başlık yapısına çeker | İki sınıfa da `8×8` JPEG blok yapısı kazandırır ve yüksek kalite (`95`) sayesinde ince doku/frekans izlerini ezmeden format kısayolunu kırar. |
| **`subsampling=0` (`4:4:4`)** | Standart `4:2:0` renk alt-örneklemesini kapatır | Renk kanallarındaki (`Cb/Cr`) ince difüzyon/VAE renk artifaktlarının yarıya düşmesini önler. |
| **Dosya boyutu (`KB`) beklentisi** | Piksel boyutu tüm dosyalarda **%100 aynı (`256×256`)** olur; dosya boyutu ise sahne detayına göre aynı **`~20–60 KB`** bandında örtüşür | Sabit `KB` zorlanmaz, ama sınıflar arası uçurum (`1.5 MB PNG` vs `60 KB JPEG`) kapanır. |
| **Çift-JPEG sigortası (`Hücre 15`)** | Eşitlenmiş dosyalar üzerinde `Kör Kısayol AUROC` ve `CPU 2B FFT AUROC` ölçülür | Kör kısayol `AUROC ≈ 0.50` çıkarken `2B FFT` yüksek kalıyorsa hem kısayol silinmiş hem AI izi korunmuştur. Eğer `Kör Kısayol > 0.65` çıkarsa eski JPEG geçmişini bastırmak için `JPEG_QUALITY = 85` yapılır + eğitimde rastgele `QF ∈ [60, 95]` artırımı eklenir. |

---

## 3. Veri Setlerini Saklamak İçin Standart Klasör ve Ağaç Yapısı

Aşağıdaki ağaç yapısı hem **`torchvision.datasets.ImageFolder`** ile doğrudan uyumludur hem de **`metadata.parquet`** üzerinden üretici bazlı analizlere ve **`train_256_pack.tar`** ile Colab A100 oturumlarına tek komutta açılmaya hazırdır:

```text
/content/deepshield_data/                     # Colab yerel çalışma kök dizini
├── eda_reports/                              # Notebook tarafından üretilen tüm adım grafikleri (12 adet PNG)
│   ├── 00_data_quality_filtering.png         # Hücre 6: Kaynak bazlı kabul / eleme nedenleri
│   ├── 01_eda_distributions.png              # Hücre 8: Format, boyut, en-boy, Laplacian, entropi, RGB
│   ├── 02_fft_and_ai_traces.png              # Hücre 10: 2B FFT + Alçak/Yüksek frekans bantları + kalıntı
│   ├── 02b_random5_real_vs_ai_freq.png       # Hücre 11: Rastgele 5 AI vs. 5 Gerçek alçak/yüksek frekans izleri
│   ├── 02c_random5_radial_comparison.png     # Hücre 11: Rastgele 5 AI vs. 5 Gerçek 1B radyal spektrum eğrileri
│   ├── 03_radial_power_profiles.png          # Hücre 12: Üretici bazlı 1B radyal FFT profilleri
│   ├── 04_low_high_frequency_components.png  # Hücre 12: Dataset geneli alçak/yüksek frekans + 2B fark haritası
│   ├── 05_dedup_and_equalization.png         # Hücre 14: Eşitleme öncesi/sonrası boyut & aynı-sahne küme dağılımı
│   ├── 06_split_balance.png                  # Hücre 15: Train / Val sınıf ve üretici dengesi
│   ├── 07_shortcut_and_fft_roc.png           # Hücre 16: Kör kısayol vs. 2B FFT ROC + frekans katsayıları
│   ├── 08_final_dataset_summary.png          # Hücre 17: Veri hattı aşama özeti ve üretici payları
│   └── 09_dataloader_batch_preview.png       # Hücre 19: PyTorch DataLoader 4×4 batch önizlemesi
│
├── raw_sampled/                              # raw_eda_metadata.parquet (geçici görseller temizlenir)
│
├── train_256/                                # Dataset 1 (Eğitim + Doğrulama — ImageFolder uyumlu)
│   ├── train/
│   │   ├── 0_real/                           # Tüm 256×256 RGB JPEG q=95 gerçek görseller
│   │   └── 1_fake/                           # Tüm 256×256 RGB JPEG q=95 AI görseller
│   ├── val/
│   │   ├── 0_real/
│   │   └── 1_fake/
│   ├── metadata.parquet                      # Tüm örneklerin tam izlenebilirlik tablosu
│   ├── metadata.csv
│   ├── dataset_manifest.json                 # Toplam sayılar, düşenler, seed, shortcut & FFT taban skorları
│   └── train_256_pack.tar                    # İsteğe bağlı tek arşiv yedeği
│
├── test_256/                                 # (Sonraki adım: Dataset 2 — Bağımsız OOD Testleri)
│   ├── ufd_256/                              # UniversalFakeDetect (19 üretici)
│   └── synthbuster_raise_256/                # SynthBuster + RAISE-1k (QF=95, 75, 50)
│
└── checkpoints/                              # 3 hibrit modelin 3-seed eğitim ağırlıkları
    ├── 01_dinov3_srm_fft/
    ├── 02_convnext_forensic/
    └── 03_spai_or_safe/
```

### `metadata.parquet` Sütun Şeması

| Sütun | Açıklama |
|---|---|
| `sample_id` | Benzersiz örnek kimliği (`{üretici}_{etiket}_{sıra}`) |
| `split` | `train` veya `val` (kesinlikle `test` yok) |
| `label` / `label_name` | `0` (`0_real`) veya `1` (`1_fake`) |
| `generator` / `source_pair` | Üretici veya gerçek kaynak adı (`adm`, `glide`, `vqdm`, `sd15`, `midjourney`, `progan`) |
| `sha256` / `phash` | Bayt özeti ve 64-bit algısal hash |
| `group_id` | Yakın-kopya çizge bileşeni kimliği (`train` ve `val` arasında sıfır kesişim) |
| `width`, `height`, `file_size_bytes` | Sabit `256`, `256` ve JPEG dosya boyutu |
| `rel_path` | `train_256/` köküne göre göreli dosya yolu (`train/0_real/....jpg`) |


---

## 7. Bölüm 2 — Tamamen Ayrı OOD Test Veriseti Hattı (`Hücre 20–32`)

Train/Val (`Hücre 01–19`) tamamlandıktan sonra aynı notebook içinde **Dataset 1'den tamamen bağımsız** OOD test seti (`Dataset 2`) hazırlanır ve Google Drive'a yedeklenir:

- **Kaynak (Sıfır Train-Test Split):** `marco-willi/synthbuster-plus` (gerçek sıkıştırılmamış **RAISE-1k** fotoğrafları + **DALL·E 2/3, Firefly, SDXL, Midjourney v5, SD2** vb. modern OOD üreticiler).
- **Ön İşleme ve Kalite Filtreleri (`Hücre 20–21`):** Train ile birebir aynı kurallar — null/bozuk kontrolü, `<256 px` eleme, düz/boş görsel eleme, `RGB`, `CenterCrop(256)` (sıfır `Resize`) ve `JPEG q=95, subsampling=0 (4:4:4)`.
- **Test EDA ve Frekans Grafikleri (`Hücre 22–26`):** `t00`–`t04` (`t02b` rastgele 5 OOD AI vs. 5 Gerçek RAISE, `t03`/`t04` dataset geneli alçak/yüksek frekans bileşenleri ve `Mean(AI) - Mean(Real)` 2B spektral fark haritası).
- **Test İçi Aynı Sahne Temizliği + Çapraz Sızıntı Kontrolü + 1:1 Denge (`Hücre 27–28`):**
  - `SHA-256` + `pHash (≤6)` + `DINOv2 ViT-S/14 (cosine ≥ 0.90)` ile test içi aynı-sahne/farklı-açı temizliği.
  - **Dataset 1 (`Train+Val`) ile Çapraz Sızıntı Kontrolü:** Train `metadata.parquet` içindeki `sha256` ve `phash` değerleriyle eşleşen en ufak örnek varsa testten silinir.
  - **Tam %50 / %50 Sınıf Dengesi (`BALANCE_TEST_1_TO_1 = True`):** Gerçek RAISE sayısı ile AI üreticileri eşit paylı olarak 1:1 dengelenir.
- **Test Kısayol Kontrolü + OOD CPU 2B FFT (`Hücre 29`):** Renk/parlaklık kısayolu (`~0.50`), bayt+renk ve Train'de eğitilen `fft_clf`'in OOD test üzerindeki üretici bazlı `AUROC` performansı (`t06_test_shortcut_and_fft_roc.png`).
- **Sıkıştırma Dayanıklılığı + Drive Arşivi (`Hücre 30–32`):** Ana `test/` (`QF=95`) yanında birebir aynı görsellerden `robustness_qf75/` ve `robustness_qf50/` üretilir; `test_256_pack.tar`, `test_metadata.parquet`, `test_dataset_manifest.json` ve `eda_reports_test/*.png` Google Drive'da `/content/drive/MyDrive/deepshield_data/test_256/` altına kalıcı olarak kaydedilir. Test `DataLoader`'ında hiçbir gürültü/artırma uygulanmaz.
