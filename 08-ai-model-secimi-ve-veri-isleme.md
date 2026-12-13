# 08 — Model Mimarisi Seçenekleri (2024–2026 Adaylar, Klasik Tabanlar ve Görsel İşleme)

> **Ne anlatıyor:** DeepShield projesinde genel AI-üretimli görsel tespiti için **kullanılabilecek model adaylarını (2024–2026 güncel omurgalar + 2021–2023 literatür taban çizgileri)** rollerine göre sıralar ve görsel okuma/eşitleme kurallarını özetler.
> **Durum Notu:** Bu belge **kesinleşmiş nihai model kararı değildir**; alternatifleri netleştirip birlikte tartışarak seçim yapabilmemiz için hazırlanmış aday havuzudur. Seçimler netleştiğinde `08.1`–`08.5` alt belgeleri güncellenecektir.

---

## Tek cümlede

Tek bir modele yaslanmak yerine **4 işlevsel katmandan** oluşan modüler bir yapı planlıyoruz; her katman için **2024–2026 çıkışlı modern omurga adayları** ile **literatür kıyaslaması için klasik taban çizgileri** masadadır ve son seçim henüz açık bırakılmıştır.

---

## 1. Girdi kapsamı: genel fotoğraf analizi

| Eksen | Veri türü | Girdi nasıl okunur? | Yüz kırpma var mı? |
|---|---|---|---|
| **Görüntü (Tekil görsel)** | Genel fotoğraflar (manzara, nesne, insan, haber/sosyal medya) | Tüm görüntü (kısayolsuz eşitlenmiş `Crop`) | **Hayır** — sahnenin tamamı üretildiği için tüm görsel analiz edilir |

---

## 2. Rol Bazlı Aday Model Havuzu (Karar Öncesi Karşılaştırma)

Literatürdeki güncel eğilim (*UnivFD* CVPR 2023, *RINE* ECCV 2024, *AIDE* ICLR 2025, *SAFE* KDD 2025, *Effort* ICML 2025, *DINO-Detect* 2025, *ARA* 2026), sıfırdan/tam ince ayarla eğitilen klasik CNN'lerin üretici parmak izine aşırı uyum (*overfitting*) yaptığını; buna karşılık **büyük ön-eğitimli görsel temel modellerin (donmuş özellik + hafif adaptör/LoRA) + frekans/kırpma sinyallerinin** çapraz-üretici genellemede çok daha güçlü kaldığını göstermektedir.

Aşağıda her rol için **önce 2024–2026 güncel adaylar**, ardından **kıyaslama amaçlı 2021–2023 klasik tabanlar** listelenmiştir.

### 1) Çok-Kipli Anlamsal Omurga Adayları (`CLIP` Alternatifleri)
*Amaç:* Görsel–metin eşleştirmesiyle eğitilmiş güçlü ön-eğitimli temsillerden **donmuş özellik çıkarımı**, **ara katman birleştirme** veya **LoRA** ile çapraz-üretici genelleme sağlamak.

| Model | Çıkış / Yayın | Kimlik (`HF` / `timm`) | Parametre | Lisans | Güçlü Yanı & Dikkat Notu |
|---|---|---|---|---|---|
| **SigLIP 2** *(Google DeepMind)* | **Şub 2025**, `arXiv:2502.14786` | `google/siglip2-{base,large}-patch16-384`, `google/siglip2-so400m-patch14-384`; `timm`: `vit_{base,large}_patch16_siglip_384.v2_webli` | B: ~86M–93.2M<br>L: ~303M<br>SO400M: ~400M | **Apache 2.0** (kod) / **CC-BY 4.0** (ağırlık) | Altyazı üretimi + öz-damıtma + maskeli tahmin kayıpları sayesinde yoğun uzamsal/yerel özellikleri v1 ve CLIP'ten güçlü; Base/Large T4/L4'te LoRA ile rahat çalışır. |
| **PE-Core** *(Meta FAIR)* | **Nis 2025**, `arXiv:2504.13181` | `facebook/PE-Core-B16-224`, `L14-336`; `timm`: `vit_pe_core_base_patch16_224.fb`, `vit_pe_core_large_patch14_336.fb` | Görsel kule:<br>B/16: ~90M<br>L/14: ~320M | **Apache 2.0** | En iyi görsel gömülerin son katman yerine **ara katmanlarda** oluştuğunu gösterir; *RINE* tarzı ara-blok füzyonu ile doğal uyum sağlar. |
| **MetaCLIP 2** *(Meta FAIR)* | **Tem/Ağu 2025**, `arXiv:2507.22062` (NeurIPS 2025) | `facebook/metaclip-2-worldwide-l14` | L/14 sınıfı | **CC-BY-NC-4.0** | Çok dilli ölçekli eğitim; ancak **ticari kullanım yasak**, yalnızca akademik deney için uygundur. |
| **MobileCLIP2** *(Apple)* | **Ağu 2025**, `arXiv:2508.20691` (TMLR) | `apple/MobileCLIP2-{S0,B,L-14}` | Mobil–Large | **Apple AMLR** | Düşük gecikme odaklı; ancak ağırlıklı olarak ticari olmayan bilimsel araştırma lisanslıdır. |
| *Klasik Taban:* **CLIP ViT-L/14** *(OpenAI)* | 2021 | `openai/clip-vit-large-patch14` | ~304M (görsel) | MIT | `UnivFD`, `RINE`, `FatFormer`, `C2P-CLIP`, `Effort` çalışmalarının ortak kıyaslama noktası; yaşlı olduğu için ana omurga değil **ablasyon referansı** adayıdır. |

---

### 2) Self-Supervised Yapısal & Yama Omurgası Adayları (`DINOv2` Alternatifleri)
*Amaç:* Metin kavramlarından bağımsız olarak **nesne geometrisi, yerel doku ve yama düzeyindeki tutarsızlıkları** yakalamak (tek başına veya çok-kipli omurgayla birleştirilerek).

| Model | Çıkış / Yayın | Kimlik (`HF` / `timm`) | Parametre | Lisans | Güçlü Yanı & Dikkat Notu |
|---|---|---|---|---|---|
| **DINOv3 ViT** *(Meta AI)* | **Ağu 2025**, `arXiv:2508.10104` | `timm >= 1.0.20`: `vit_{small,base,large}_patch16_dinov3.lvd1689m` | S: ~21.6M<br>B: ~85.7M<br>L: ~300M | **DINOv3 License** *(ticari açık; askeri/ITAR yasak; HF gated onay)* | *Gram Anchoring* sayesinde piksel/yama düzeyindeki yoğun öznitelik bozulmasını önler. `DINO-Detect` ve `ARA` (2025–2026) doğrudan bu tabanı kullanır. |
| **C-RADIOv4** *(NVIDIA Research)* | **Oca 2026**, `arXiv:2601.17237` | `nvidia/C-RADIOv4-SO400M`, `nvidia/C-RADIOv4-H` | SO400M: ~412M–431M<br>-H: ~631M–653M | **NVIDIA Open Model License** | **SigLIP2 + DINOv3 + SAM3** öğretmenlerini tek ViT omurgasında birleştirir; iki ayrı model yerine tek birleşik omurga seçeneği sunar. |
| **AIMv2** *(Apple)* | **Kas 2024**, `arXiv:2411.14402` (CVPR 2025) | `apple/aimv2-large-patch14-224`, `timm/aimv2_large_patch14_224.apple_pt` | ~0.3B – ~3B | **Apple AMLR / ASCL** | Otoregresif yama+metin ön-eğitimi güçlüdür; ancak Apple lisansı ticari senaryoda kısıtlayıcı olabilir. |
| **Web-SSL / Web-DINO** *(Meta FAIR)* | **Nis 2025**, `arXiv:2504.01017` (ICCV 2025) | `facebook/webssl-dino300m` | 300M – 7B | **CC-BY-NC-4.0** | Ticari kullanım yasak olduğundan yalnızca akademik kıyaslama için düşünülebilir. |
| *Klasik Taban:* **DINOv2** *(Meta AI)* | 2023 | `facebook/dinov2-base` / `large` | B: ~86M, L: ~304M | Apache 2.0 | Eski kıyaslama tablolarında referans olarak tutulabilir. |

---

### 3) Uzamsal İnce Ayar & Grad-CAM (XAI) Omurgası Adayları (`ConvNeXt` / `Swin-Tiny` Alternatifleri)
*Amaç:* İnce ayar (*fine-tuning*) davranışını donmuş özelliklerle kıyaslamak ve `pytorch-grad-cam` ile temiz 2B uzamsal ısı haritaları üretmek.

| Model | Çıkış / Yayın | Kimlik (`timm` / Repo) | Parametre | Lisans | Grad-CAM & T4/L4 Uygunluğu |
|---|---|---|---|---|---|
| **DINOv3 ConvNeXt** *(Meta AI)* | **Ağu 2025**, `arXiv:2508.10104` | `timm >= 1.0.20`: `convnext_{tiny,small,base}.dinov3_lvd1689m` | T: ~27.8M<br>S: ~49.5M<br>B: ~87.6M | **DINOv3 License** | Saf 2B `[B, C, H, W]` özellik haritası ile Grad-CAM doğrudan çalışır; ImageNet yerine 1.69B görselli DINOv3 SSL damıtması taşır. |
| **RDNet** *(Naver AI)* | **ECCV 2024** | `timm`: `rdnet_{tiny,small,base}` | T: ~23.86M<br>S: ~50.44M<br>B: ~87.45M | **Apache 2.0** | Modernize edilmiş DenseNet çok ölçekli öznitelik yeniden kullanımı sağlar; saf 2B konvolüsyonlarıyla Grad-CAM uyumludur ve gated onay istemez. |
| **MambaOut** | **CVPR 2025** | `timm`: `mambaout_{femto,tiny,small,base}` | Femto: ~7.3M<br>T: ~26.55M<br>S: ~48.5M | **Apache 2.0** | Özel `mamba_ssm` CUDA derlemesi olmadan Gated CNN blokları kullanır; Colab'da sorunsuz çalışır ve Grad-CAM uyumludur. *(Buna karşın `VMamba`/`Vim` 2024 `mamba_ssm` derleme riski taşır.)* |
| **OverLoCK** | **Şub 2025**, `arXiv:2502.20087` (CVPR 2025 Oral) | `LMMMEng/OverLoCK` *(yerleşik `timm` desteği doğrulanmadı)* | XT: ~16M, T: ~33M<br>S: ~56M, B: ~95M | **Apache 2.0** | Dinamik çekirdekli saf ConvNet; ancak doğrudan `timm` kolaylığı bulunmadığı için entegrasyon maliyeti biraz daha yüksektir. |
| **StarNet / RepViT / SHViT** | **CVPR 2024** | `timm`: `starnet_s1`–`s4`, `repvit_m0_9...`, `shvit_s1`–`s4` | ~3.7M – ~16.7M | Apache 2.0 *(SHViT repo kökü kontrol edilmeli)* | Ultra hafif / mobil çıkarım ve hızlı ön-deney hattı için uygundur. |
| *Klasik Taban:* **ConvNeXt-Small / Swin-Tiny** | 2021–2022 | `timm`: `convnext_small`, `swin_tiny_patch4_window7_224` | ~28M – ~50M | Apache 2.0 / MIT | Eski çalışmalarla karşılaştırma satırı olarak tutulabilir. |

---

### 4) Frekans Tabanı & 2024–2026 Tespit/Adaptasyon Teknikleri
Ana omurgalardan bağımsız veya onların üstüne eklenebilecek güncel tespit yaklaşımları:

- **Eğitimsiz Frekans Tabanı (`2B FFT Radyal Güç Spektrumu + Lojistik Regresyon`):** Sıfır GPU maliyetiyle frekans izinin hangi üreticide çalıştığını ve sıkıştırma altında ne kadar hızlı çöktüğünü gösterir.
- **Kırpma Öncelikli Ön-İşleme (`SAFE`, KDD 2025, `arXiv:2408.06741`):** *Resize* işleminin yüksek frekanslı üretim izlerini silmesini önlemek için rastgele kırpma ve yama maskeleme yaklaşımı.
- **Hibrit Frekans Dalı (`AIDE` yaklaşımı, ICLR 2025, `arXiv:2406.19435`, MIT kod):** Yüksek-düzey anlamsal/SSL omurgayı, yama bazlı DCT ve SRM yüksek-geçiren gürültü süzgeçleriyle destekleme fikri.
- **Adaptasyon & Ara-Katman Yöntemleri:**
  - **RINE** (ECCV 2024, CC BY-SA 4.0): Son katman yerine ara Transformer bloklarından özellik füzyonu.
  - **Effort** (ICML 2025, `arXiv:2411.15633`, CC-BY-NC-4.0): SVD ile dik alt-uzay uyarlaması (ticari olmayan lisans uyarısıyla).
  - **ARA** (Ağu 2026, `arXiv:2608.15196`) & **DINO-Detect** (Kas 2025, `arXiv:2511.12511`): DINOv3 üzerinde LoRA sırasında öznitelik geometrisini koruma ve bulanıklık/sıkıştırma damıtması.

---

## 3. Modelleri besleyen görsel okuma ve eşitleme kuralları

Model seçimi ne olursa olsun, **görseli modele nasıl okuttuğun** en az omurga kadar sonucu belirler (*Fake or JPEG?* ECCV 2024, *SAFE* KDD 2025):

1. **Ortak format & meta temizliği:** Tüm görseller `ImageOps.exif_transpose` ile düzeltilir, `RGB` moduna çevrilir, EXIF/PNG-text chunk'ları silinir.
2. **JPEG Kalite Faktörü (QF) eşitlemesi:** Gerçeklerin çoğu JPEG, sentetiklerin çoğu PNG olduğu için temiz test ve eğitim setlerinde iki sınıfın sıkıştırma geçmişi eşitlenir (ör. aynı JPEG kalitesine getirme + eğitimde rastgele `JPEG QF ∈ [50, 95]` artırımı).
3. **`Resize` yerine `Crop` önceliği:**
   - Küçültme (`Resize`) yüksek frekanslı üretim izlerini silip interpolasyon izi ekler.
   - Kısa kenarı çok küçük (`< 256 px`) görseller elenir; çözünürlük bandı hizalandıktan sonra eğitimde **`RandomCrop`**, testte **`CenterCrop`** tercih edilir. *(Seçilecek ViT/ConvNeXt ön-işlemcisinin varsayılan `Resize + CenterCrop` davranışı bilinçli olarak kontrol edilmelidir.)*
4. **Kör kısayol testi:** Eğitim öncesi yalnızca ortalama renk, standart sapma ve dosya boyutuna bakan basit bir modelin `AUROC ≈ 0.50` verdiğinden emin olunur.

---

## 4. Birlikte Karar Vereceğimiz Açık Sorular (Sonraki Adım)

Alt belgeleri (`08.1`–`08.5`) güncellemeden önce şu **4 kararda** uzlaşmamız gerekiyor:

1. **Çok-Kipli Omurga:** Ana anlamsal omurgada **`SigLIP 2`** mi, ara-katman vurgulu **`PE-Core`** mı, yoksa ikisini `DINOv3` ile tek modelde birleştiren **`C-RADIOv4`** mü seçilsin?
2. **SSL Omurgası:** Bağımsız ikinci omurga olarak **`DINOv3 ViT`** kullanılsın mı, yoksa `C-RADIOv4` seçilirse ayrı bir SSL omurgasına gerek kalmasın mı?
3. **Uzamsal + Grad-CAM Omurgası:** **`DINOv3 ConvNeXt`** mi, tamamen **Apache 2.0** ve *gated* onaysız **`RDNet` (ECCV 2024)** veya **`MambaOut` (CVPR 2025)** mı tercih edilsin?
4. **Lisans & Eski Taban Stratejisi:**
   - Tamamen açık/ticari uyumlu bir yığın (`Apache 2.0` / `MIT` / `DINOv3 License`) mı hedefleniyor?
   - Eski **`CLIP ViT-L/14 (2021)`** ve **`DINOv2 (2023)`** sadece deney bölümünde **küçük bir literatür kıyaslama (ablasyon) satırı** olarak mı tutulsun?
