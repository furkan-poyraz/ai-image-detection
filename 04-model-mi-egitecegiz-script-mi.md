# 04 — Soru: "Sıfırdan yapay zekâ modeli mi eğiteceğiz, yoksa hazır modellerle bir yazılım ve deney hattı mı kuracağız?"

> **Özet:** Bu belge, projede "model eğitimi" ile "yazılım mühendisliği / deney altyapısı" arasındaki gerçek iş dağılımını, kullanacağımız dört yaklaşım seviyesini ve ortaya çıkacak tekrarlanabilir deney çatısını anlatır.

---

## Kısa cevap

**İkisi bir arada — ama sıfırdan model eğitmeyeceğiz; ağırlık merkezimiz uçtan uca yazılım ve deney hattı olacak.**

- **Hazır ön-eğitimli modelleri temel alacağız:** Büyük veri kümelerinde görmeyi zaten öğrenmiş modelleri (`CLIP ViT-L/14`, `DINOv2`, `ConvNeXt-Small`, `Swin-Tiny`) kendi problemimize uyarlayacağız (bkz. `08-ai-model-secimi-ve-veri-isleme.md`).
- **Mühendisliğin ~%85'i kod ve deney altyapısıdır:** Veriyi kısayolsuz eşitleme, yakın-kopyaları temizleme, çapraz-üretici ve bozulma matrislerini üretme, skor kalibrasyonu, Grad-CAM görselleştirme, web arayüzü ve PDF raporu.
- **Model eğitimi işin ~%15'lik ama en kritik ölçüm ayağıdır:** İnce ayar (*fine-tuning*), `LoRA` adaptasyonu ve donmuş özellikler üzerinde sınıflandırıcı eğitimi doğrudan bu altyapının üzerinde koşar.

> [!TIP]
> **Projenin asıl mühendislik değeri:** Projede tek bir `.pt` ağırlık dosyası değil; **ayar dosyasıyla yönetilen, tekrarlanabilir, tek komutla karşılaştırma tablosu ve ısı haritası üreten modüler bir yazılım sistemi** teslim ediyoruz.

---

## "Model eğitmek" dediğimiz şeyin 4 seviyesi

Yapay zekâ projelerinde "model eğitimi" tek bir anlama gelmez. Projede nereye odaklandığımızı netleştirmek için dört seviyeyi ayırıyoruz:

| Seviye | Yaklaşım | Ne yapılır? | Süre & Kaynak | DeepShield'daki Yeri |
|---|---|---|---|---|
| **1** | **Sıfırdan eğitim** | Rastgele ağırlıklarla milyonlarca görselde baştan eğitim | Binlerce GPU saati | ❌ **Yapmayacağız** (proje ölçeğinde gereksiz ve verimsiz) |
| **2** | **İnce ayar (`Fine-tuning` & `LoRA`)** | Hazır ön-eğitimli modelin (`ConvNeXt-Small`, `Swin-Tiny` veya `CLIP + LoRA`) ağırlıklarını kendi eşitlenmiş verimizle güncelleme | Saatler düzeyinde (GPU) | ✅ **Ana piksel/doku ve adaptasyon ayağı** |
| **3** | **Donmuş model + Doğrusal başlık** | `CLIP` / `DINOv2` ağırlıklarını dondurup çıkarılan özet vektörler üzerine hafif sınıflandırıcı (Lojistik Regresyon / Linear Head) kurma | Dakikalar (GPU veya CPU) | ✅ **Çapraz-üretici genelleme lideri** |
| **4** | **Eğitimsiz istatistiksel taban** | Sinir ağı eğitmeden `2B FFT` radyal güç spektrumu çıkarıp klasik eşik / lojistik regresyon uygulama | Dakikalar (Yalnızca CPU) | ✅ **Karşılaştırma tabanı (`H1`–`H3`)** |

---

## Hangisini seçiyoruz?

**2, 3 ve 4'ün tamamını.** Çünkü DeepShield'ın temel bilimsel sorusu bunları yan yana yarıştırmak üzerine kurulu:

> *"Bir modeli uçtan uca fine-tune ettiğimizde mi görmediği üreticilere daha iyi genelliyor, yoksa büyük bir temel modelin (`CLIP` / `DINOv2`) donmuş temsillerini kullandığımızda mı? Ve klasik frekans analizi (`2B FFT`) bunların neresinde kalıyor?"*

Dolayısıyla bu üç yaklaşım birbirine ek yük değil, **sonuç tablosunun doğrudan karşılaştırılan üç ana satırıdır.**

---

## İş yükü nereye gidiyor?

| Bileşen | Tahmini Pay | GPU Şart mı? | Neden kritik? |
|---|---|---|---|
| **Veri hattı ve eşitleme** | ~%35 | Hayır | Format (`JPEG`/`PNG`), çözünürlük (`Crop`), yakın-kopya ve grup-bazlı bölme burada yapılır (`07`) |
| **Değerlendirme ve analiz** | ~%25 | Hayır | `N×N` çapraz-üretici matrisi, bozulma eğrileri, `ECE` kalibrasyonu, `Grad-CAM` çıktıları |
| **Web arayüzü + PDF raporu** | ~%25 | Hayır | Kullanıcının görsel yükleyip şüphe skoru, ısı haritası ve teknik özet aldığı ürün katmanı |
| **Model eğitimi ve koşular** | ~%15 | Evet | İnce ayar, `LoRA` ve çoklu tohum (`3 seed`) deneyleri |

Eğitim döngüsünün kendisi `timm`, `open_clip` ve `transformers` ile birkaç yüz satırlık standart bir koddur. Asıl mühendislik ve bilimsel sağlamlık, veri hattında gizlidir: örneğin gerçekler `JPEG`, sahteler `PNG` kalırsa model sahteliği değil dosya biçimini ezberler ve %99 doğruluk alsa bile gerçek dünyada çöker (ayrıntısı [01-nerede-cokuyor-caprazuretici-matris.md](01-nerede-cokuyor-caprazuretici-matris.md) ve [07-veri-kumeleri-ve-guvenilirlik.md](07-veri-kumeleri-ve-guvenilirlik.md) içinde).

---

## Dağınık script yerine: Tekrarlanabilir Deney Çatısı

Yazacağımız kod rastgele bir Jupyter not defteri yığını değil, şu dört ilkeye oturan temiz bir Python projesi olacak:

1. **Yapılandırma dosyadan okunur (`YAML` / `JSON`):** Model adı, veri yolu, kırpma boyutu, öğrenme oranı ve tohum sayısı kod içine gömülmez; her deney bir ayar dosyasından sürülür.
2. **Tam tekrarlanabilirlik (`Reproducibility`):** Rastgele tohumlar sabitlenir; her koşu kendi klasörüne model ağırlığını, ayar kopyasını, eğitim günlüğünü ve metrik özetini kaydeder.
3. **Tek komutla raporlama:** `python evaluate.py --config cfg.yaml` çalıştırıldığında tüm `AUROC`, `TPR@FPR=%1`, `EER` tabloları (`CSV`) ve ısı haritaları (`PNG`) otomatik üretilir.
4. **Modüler mimari:** Veri yükleme, ön-işleme/bozulma, model tanımları, eğitim, değerlendirme ve web arayüzü ayrı modüllerde yaşar; bir modeli değiştirmek veri hattını bozmaz.

---

## Önerilen çalışma sırası (Ucuzdan pahalıya)

| Sıra | Adım | GPU Maliyeti | Elde edilen çıktı |
|---|---|---|---|
| **1** | **Eşitlenmiş veri hattı + `2B FFT` tabanı** | Yok (CPU) | Kısayol kontrollerinden geçmiş temiz veri + ilk taban ölçüm |
| **2** | **Donmuş `CLIP` & `DINOv2` matrisi (Seviye 3)** | Çok düşük (saatler değil dakikalar/birkaç saat) | Tüm `N×N` çapraz-üretici tablosunun ilk eksiksiz taslağı |
| **3** | **Bozulma denemeleri (test anı)** | Çok düşük (yalnızca çıkarım) | `JPEG`, küçültme ve sosyal medya zinciri altındaki düşüş grafikleri |
| **4** | **`ConvNeXt-Small` / `Swin-Tiny` fine-tuning & `LoRA` (Seviye 2)** | Orta (GPU eğitim koşuları) | İnce ayar kıyaslaması, çoklu tohum (`mean ± std`) ve `Grad-CAM` ısı haritaları |
| **5** | **Kalibrasyon, arayüz ve PDF raporu** | Yok (CPU) | Çalışan son kullanıcı demosu ve teknik ön değerlendirme raporu |

> [!NOTE]
> Önce hızlı çalışan Seviye 4 ve Seviye 3 ile bütün karşılaştırma tablolarının iskeletini kurmak, ardından Seviye 2 (`fine-tuning` ve `LoRA`) koşularını kesinleşmiş veri protokolü üzerinde çalıştırmak hem zaman kaybını önler hem deney hatalarını en aza indirir.

---

## Özet

- Sıfırdan ağ eğitmiyoruz; hazır temel modelleri (`CLIP`, `DINOv2`, `ConvNeXt`, `Swin`) bilimsel bir protokolle **ölçüyor, karşılaştırıyor ve fine-tuning / LoRA ile uyarlıyoruz**.
- Projenin ağırlığı dağınık scriptlerde değil, **tekrarlanabilir bir deney çatısı + kısayolsuz veri hattı + açıklanabilir arayüz** bütününde toplanıyor.
