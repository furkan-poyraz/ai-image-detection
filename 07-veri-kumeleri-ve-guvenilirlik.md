# 07 — Veri kümeleri rehberi: hangileri var, hangisi ne kadar güvenilir?

> **Ne anlatıyor:** DeepShield (AI-üretilmiş görüntü tespiti) için kullanılabilecek açık veri kümelerini, erişim/lisans koşullarını, boyutlarını ve **"yüksek doğruluk yanılsaması" yaratan tuzaklarını** özetler.
> **Durum notu:** Aşağıdaki boyut, lisans ve erişim bilgileri resmî proje sayfaları / Hugging Face / Zenodo / makale kayıtlarından derlenmiştir; indirmeye başlamadan önce her bağlantının güncel indirme hızı ve disk bütçesi pratikte doğrulanmalıdır.

---

## Tek cümlede

Veri kümesinin kalitesi **kaç milyon resim içerdiğiyle değil**, gerçek ve sahte sınıflar arasında **dosya biçimi (JPEG vs. PNG), çözünürlük ve içerik kısayolu bırakıp bırakmadığıyla** ölçülür; bu yüzden büyük ve dağınık tek bir arşiv yerine, **biçimi eşitlenmiş kontrollü bir çekirdek + güncel kapalı/açık üreticili bir test kümesi** kurmak en güvenilir yoldur.

---

## 1. Veri kümesini "güvenilir" yapan 4 ölçüt

Bir veri kümesinde model %98 AUROC alıyorsa bu iki anlama gelebilir: ya model gerçekten sahteliği yakalıyor, ya da veri kümesindeki bir **kısayolu (shortcut)** ezberliyor. Bir veri kümesini seçerken şu dört soruya bakılır:

1. **Biçim ve sıkıştırma simetrisi (JPEG vs. PNG tuzağı):** Gerçek fotoğraflar genelde kayıplı JPEG, yapay zekâ çıktıları ise sıkça kayıpsız PNG olarak dağıtılır. İki sınıf aynı sıkıştırma geçmişine getirilmezse model *"PNG = sahte"* öğrenir.
2. **Çözünürlük ve yeniden örnekleme izi:** Gerçek fotoğraflar rastgele boyutlardan küçültülüp, sahteler sabit `512×512` veya `1024×1024` üretiliyorsa model yeniden boyutlandırma filtresini ezberler.
3. **Üretici güncelliği:** Yalnızca 2019–2020 dönemi GAN'larını (ProGAN, StyleGAN) içeren kümeler, günümüz difüzyon/akış modellerini (SDXL, FLUX, Midjourney v5/v6, DALL·E 3) temsil etmez.
4. **Yakın-kopya ve özne/kaynak sızıntısı (`near-duplicate / subject-level data leakage`):** Aynı sahnenin/nesnenin farklı açılardan çekimleri, kırpılmış veya yeniden sıkıştırılmış kopyaları ya da aynı kaynak fotoğraf/prompt türevleri hem eğitim hem test bölmesine düşerse model genelleme yerine **ezberleme** yapar ve test başarımı yapay olarak şişer.

---

## 2. Görüntü (AI-Üretilmiş Görüntü) Veri Kümeleri

### 2.1 GenImage (NeurIPS 2023)
- **Ne içerir:** ImageNet'in 1.000 sınıfı temel alınarak üretilmiş **1 milyondan fazla** gerçek–sahte görüntü çifti.
- **Üreticiler (8 model):** Midjourney, Stable Diffusion v1.4, Stable Diffusion v1.5, ADM, GLIDE, Wukong, VQDM, BigGAN.
- **Boyut ve erişim:** Tamamı **500 GB+**. Resmî GitHub deposundan (`GenImage-Dataset/GenImage`) Google Drive bağlantıları veya Kaggle / Hugging Face (ör. Arrow formatlı aynalar) üzerinden indirilebilir; form gerekmez. Alt kümeler hâlinde (üretici başına) indirilebilir.
- **Lisans:** CC BY-NC-SA 4.0 (ticari olmayan araştırma kullanımı).
- **Güvenilirlik ve tuzaklar:**
  - ⚠️ **Bilinen kısayol sorunu:** Literatürde (*"Fake or JPEG?"* vb. çalışmalar) GenImage üzerinde ciddi **JPEG kalite faktörü ve çözünürlük yanlılığı** tespit edilmiştir (ImageNet gerçekleri JPEG, sentetikler farklı sıkıştırma/boyutta).
  - **Nasıl güvenilir kullanılır:** Doğrudan ham hâliyle eğitilmemeli; her iki sınıf da aynı çözünürlüğe ve ortak JPEG kalite düzeyine eşitlendikten sonra kullanılmalıdır. Ayrıca tüm 500 GB'ı indirmek yerine üretici başına dengeli bir alt örneklem (ör. her üreticiden birkaç bin görüntü) Colab Pro bütçesi için çok daha uygundur.

### 2.2 SynthBuster (Bammey, 2023)
- **Ne içerir:** **9 farklı modern metinden-görüntüye modelden** üretilmiş 1.000'er görüntü (toplam **9.000 sentetik görüntü**).
- **Üreticiler (9 model):** DALL·E 2, DALL·E 3, Adobe Firefly, Midjourney v5, Stable Diffusion 1.3, SD 1.4, SD 2, SDXL, GLIDE.
- **Boyut ve erişim:** `synthbuster.zip` yaklaşık **12,4 GB**. Zenodo üzerinden (`10.5281/zenodo.10066460`) form doldurmadan doğrudan indirilebilir.
- **Lisans:** CC-BY-4.0.
- **Güvenilirlik ve tuzaklar:**
  - ✅ **Çok yüksek değer:** Boyutu Colab Pro için idealdir ve kendi bilgisayarında çalıştıramayacağın ticari modelleri (DALL·E 3, Firefly, Midjourney v5) temiz şekilde sunar.
  - ⚠️ **Dikkat:** Yalnızca sentetik görüntüleri içerir. Promptlar **RAISE-1k** ham fotoğraf kümesinden türetilmiştir, ancak gerçek RAISE-1k görüntüleri paketin içinde gelmez — gerçek sınıf için RAISE-1k'yı ayrıca indirip sıkıştırma/biçimi eşitlemek gerekir.

### 2.3 OpenFake (2025 — Hugging Face)
- **Ne içerir:** Sosyal medya ve haber bağlamına yakın (X, Reddit, Bluesky kaynaklı gerçek görüntüler ve bunların açıklamalarından açık/kapalı modellerle üretilmiş sentetik karşılıkları) büyük ölçekli güncel veri kümesi.
- **Boyut ve erişim:** Hugging Face üzerinde `ComplexDataLab/OpenFake` deposunda (**1M–10M** ölçeğinde). Programatik olarak (`datasets` kütüphanesi veya streaming ile) kısmi indirme yapılabilir.
- **Lisans:** CC-BY-NC-4.0 (bazı kapalı model alt kümelerinde ek ticari olmayan kısıtlar bulunabilir).
- **Güvenilirlik ve tuzaklar:**
  - ✅ Güncel üreticileri ve gerçek dünya sosyal medya konularını (yalnızca stüdyo nesnesi değil, insan/olay/meme bağlamını) kapsadığı için GenImage'e göre çok daha günceldir.
  - ⚠️ Çok büyük olduğu için tamamı değil, akış (streaming) yoluyla kontrollü alt örneklem çekilmelidir.

### 2.4 ArtiFact (Rahman et al., ICIP 2023)
- **Ne içerir:** Yaklaşık **2,5 milyon görüntü** (~965 bin gerçek, ~1,53 milyon sahte) ve **25 farklı üretici** (13 GAN, 7 difüzyon, 5 diğer).
- **Erişim:** Kaggle ve proje GitHub sayfası üzerinden açık erişimli.
- **Güvenilirlik:** Üretici çeşitliliği çok yüksek olduğu için çapraz-üretici testlerinde sıkça referans verilir; ancak çok sayıda farklı alt veri kümesinden derlendiği için kaynak/çözünürlük eşitlemesi burada da zorunludur.

### 2.5 Chameleon (ICLR 2025 — AIDE makalesi)
- **Ne içerir:** İnsan gözünü yanıltacak düzeyde yüksek kaliteli, sonradan düzenlenmiş/gerçekçi sentetik görüntülerden oluşan zorlayıcı "sanity check" test kümesi (`shilinyan99/AIDE`).
- **Erişim ve güvenilirlik:** Mevcut birçok dedektörün gerçek dünyada neden çöktüğünü göstermesi açısından literatürde çok güçlü bir test kümesidir; ancak **doğrudan açık indirme bağlantısı yerine yazarlara e-posta ile erişim talebi** gerektirebilir. Zaman planında gecikme riski taşır.

### 2.6 ForenSynths / CNNDetection (Wang et al., CVPR 2020)
- **Ne içerir:** ProGAN ve 10 klasik GAN/dönüştürücü modeli (StyleGAN, StyleGAN2, BigGAN, CycleGAN, StarGAN, GauGAN vb.).
- **Güvenilirlik:** Tarihsel taban çizgisi ("difüzyon öncesi GAN dönemi") için iyidir; ancak tek başına kullanıldığında güncel difüzyon/FLUX modellerine dair hiçbir şey söylemez. Yalnızca *"mimari ailesi değişince (difüzyon ↔ GAN) çöküş"* sütunu için yardımcı olarak düşünülebilir.

### 2.7 CIFAKE — ❌ Uzak Durulmalı
- **Ne içerir:** CIFAR-10 gerçekleri + Latent Diffusion sahtelerinden oluşan 120.000 görüntü.
- **Neden güvenilir değil:** Tüm görüntüler **32×32 piksel** çözünürlüktedir. Bu boyutta kamera sensörü gürültüsü, yüksek frekanslı doku izleri ve difüzyon artifaktları tamamen kaybolur; model yalnızca kaba renk/kompozisyon farklarına tutunur. Adli inceleme / doğrulama demosu için yanıltıcıdır.

---

## 3. Özet Karşılaştırma Tablosu

| Veri Kümesi | Tür | Ölçek / Boyut | Erişim | Kısayol / Güvenilirlik Notu | DeepShield'daki Rolü |
|---|---|---|---|---|---|
| **SynthBuster** | Görüntü (9 modern model) | 9.000 sahte (~12,4 GB) | Açık (Zenodo, form yok) | ✅ Çok temiz; yanında gerçek küme (RAISE-1k) gerekir | Ana OOD / ticari üretici testi |
| **GenImage** | Görüntü (8 model) | 1M+ çift (tam 500 GB+, alt küme seçilebilir) | Açık (Drive/Kaggle/HF) | ⚠️ JPEG/PNG ve çözünürlük yanlılığı yüksek; **eşitlenmeli** | Ana çok-üreticili eğitim & matris |
| **OpenFake** | Görüntü (güncel sosyal medya) | 1M–10M (streaming ile alt küme) | Açık (HF, CC-BY-NC-4.0) | ✅ Güncel üreticiler ve gerçekçi içerik | Güncel test / eğitim takviyesi |
| **ArtiFact** | Görüntü (25 model) | ~2,5M | Açık (Kaggle/GitHub) | ⚠️ Çok kaynaklı; biçim/boyut eşitlemesi şart | GAN + Difüzyon çeşitliliği |
| **Kendi Üretilen Küme** | Görüntü (SD1.5/SDXL/FLUX) | İhtiyaca göre (ör. 3×2.000) | Colab'da yerel üretim | ✅ **En güvenilir kontrol grubu** (kısayol = 0) | Kısayolsuz altın standart test |
| **Chameleon** | Görüntü (zor test) | Yüksek gerçekçilikte test | E-posta talebi gerekir | ✅ Zorlayıcı ama erişimi yavaş olabilir | İsteğe bağlı ek test |
| **CIFAKE** | Görüntü (32×32) | 120K | Açık | ❌ **Güvenilir değil** (32×32 adli izleri siler) | Kullanma |

---

## 4. DeepShield İçin Önerilen Somut Veri Paketi (Colab Dostu)

Zaman ve kredi kaybını önlemek için form beklemeyen, hemen indirilebilir bir görüntü çekirdeği kurmak en güvenli stratejidir:

- **Eğitim / Matris tabanı:** `GenImage` içinden seçilen 3–4 modelden (ör. SD v1.5, Midjourney, ADM, BigGAN) **her biri 3.000–5.000 görüntülük dengeli alt küme** + `OpenFake`'ten güncel alt örneklem.
- **Bağımsız güncel/ticari test:** `SynthBuster` (12,4 GB — DALL·E 3, Midjourney v5, Firefly, SDXL) + gerçek eşlenik havuzu.
- **Kısayolsuz kontrol kümesi:** Aynı gerçek fotoğraf havuzundan alınan başlıklarla Colab'da **SD 1.5, SDXL ve FLUX.1 schnell** ile üretilmiş küçük bir küme (ör. üretici başına 1.000–2.000 görüntü).

---

## 5. Veriyi İndirdikten Sonra Zorunlu Güvenilirlik Protokolü

Herhangi bir deneye başlamadan önce tüm görüntülerden şu **4 kontrol** geçirilmelidir:

- [ ] **Tek gerçek havuzu + tek ön-işleme:** Eğitimdeki her üretici aynı gerçek görüntü havuzuna karşı eğitilmeli; gerçek ve sahte sınıfların ikisi de önce aynı çözünürlüğe getirilip aynı dosya biçimi/kalitesiyle (ör. `JPEG q=95` veya kayıpsız yeniden kodlanmış ortak PNG) kaydedilmelidir.
- [ ] **Kör kısayol testi (sanity check):** Basit bir modelin yalnızca dosya boyutu, ortalama parlaklık/renk histogramı veya kenar oranıyla sınıfları ayırıp ayıramadığı kontrol edilmelidir. Ayırabiliyorsa veri hattında sızıntı/biçim hatası vardır.
- [ ] **Yakın-kopya temizliği ve grup-bazlı bölme:** Eğitim/doğrulama/test bölünmesi **rastgele yapılmamalı**; önce yakın-kopyalar ve aynı kaynak/prompt grupları kümelenip `StratifiedGroupKFold` / `GroupShuffleSplit` ile bölünmelidir (ayrıntısı ve Python şablonları için bkz. [07.1 — Yakın-kopya ve özne/kaynak sızıntısı önleme rehberi](07.1-near-duplicate-ve-ozne-sizintisi.md)).
- [ ] **Özel/sıfır-gün doğrulama:** İnternetten veya kendi telefon kameran + güncel araçlarla çekeceğin 50–100 görsellik küçük bir **"gerçek hayat mini testi"** tutmak, canlı demoda ve doğrulama testlerinde veri kümesi dışı güvenilirliği gösterir.
