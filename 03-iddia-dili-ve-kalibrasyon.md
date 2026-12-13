# 3 — "Adli bilişim / mahkeme delili" dilini neden düşürmeliyiz

> **Ne anlatıyor:** Bir dedektörün ürettiği "%96,4 sahte" sayısının neden olasılık
> olmadığını, taban oran (base rate) etkisinin yanlış alarmları neden boğucu hâle
> getirdiğini, ve "adli bilişim platformu" iddiasının neden savunulamaz
> olduğunu sıfırdan anlatır. Sonunda: ne diyeceğiz, nasıl yazacağız.
> **Tarih:** 2026-10-22

---

## Tek cümlede

"Adli bilişim platformu, mahkeme delili" iddiası **kaldırılamayacak bir ispat yükü**
getiriyor: kalibre edilmiş olasılık, belgelenmiş hata oranı, delil zinciri. Bunları
karşılayamayız — ama **karşılamak zorunda da değiliz**. Dili "doğrulama yardımcısı /
şüphe skoru / insan incelemesi için önceliklendirme"ye çevirmek hem dürüst hem de
teknik olarak güçlü bir pozisyon.

---

## 1. Önce sorun: "%96,4 sahte" ne anlama geliyor (ipucu: sandığın şey değil)

`deepshield_proje_detayi.md` şöyle bir çıktı örneği veriyor:

> *"%96,4 Sahte — Stable Diffusion XL ile üretilmiş olma olasılığı yüksek"*

Bu cümle bir **olasılık iddiası**. Yani "böyle 1000 görüntü gösterirsen, yaklaşık 964'ü
gerçekten sahte olur" demek. Peki model bunu garanti ediyor mu?

**Hayır.** Sinir ağının son katmanındaki softmax çıktısı 0.964 olabilir, ama bu sayı
bir olasılık olarak **kalibre değildir**. Modern sinir ağları sistematik olarak
**aşırı özgüvenlidir** (overconfident): çıktı 0.96 derken gerçek isabet oranı %80
olabilir, hatta daha az.

> **Benzetme.** Hep "eminim" diyen bir arkadaşın var. %99 eminim dediklerinin %70'i
> çıkıyor, %60 eminim dediklerinin de %70'i çıkıyor. Bu arkadaş bilgili olabilir —
> ama **özgüven ifadesi bilgi taşımıyor**. Kalibrasyon, bu ifadeyi düzeltmek demek.

---

## 2. Kalibrasyon nedir, nasıl ölçülür, nasıl düzeltilir

**Ölçmek — güvenilirlik diyagramı (reliability diagram):**

1. Test kümesindeki tüm görüntüleri skorlarına göre kovalara ay: [0.0-0.1], [0.1-0.2], ...
2. Her kova için iki sayı hesapla: (a) ortalama skor, (b) o kovada gerçekten sahte olanların oranı.
3. Bu ikisini karşılıklı çiz. Kusursuz kalibrasyon = 45 derecelik köşegen.

```
gerçek sahte oranı
   1.0 |                      /  <- ideal (köşegen)
       |                    /
       |                 /  o    <- model burada: skor 0.95 dediğinde
       |              /   o         gerçek oran 0.78 -> aşırı özgüven
       |           / o
       |        /o
   0.0 +--------------------------
       0.0      model skoru      1.0
```

**Tek sayıya indirmek:** **ECE** (Expected Calibration Error) — kovalardaki sapmaların
ağırlıklı ortalaması. Düşük iyi.

**Düzeltmek:** En basit ve en etkili yöntem **sıcaklık ölçeklendirme** (temperature
scaling): softmax'tan önceki değerleri tek bir T sayısına bölersin, T'yi ayrı tutulmuş
bir doğrulama kümesinde en iyi kalibrasyonu verecek şekilde seçersin. Tek parametre,
dakikalar sürer, doğruluğu hiç değiştirmez — sadece skorların anlamını düzeltir.

> ⚠️ Kalibrasyon ve aşırı özgüven üzerine iyi bilinen bir literatür var ama bu belgede
> **doğrulanmış künye vermiyorum**; atıf koyacaksan kaynağı bulup okumalısın.

**Ve kritik bağlantı (belge 1 ile):** Kalibrasyonu IID doğrulama kümesinde yaparsın.
Üretici değişince (OOD) kalibrasyon da çöker — model yanlış cevapları yine özgüvenle
verir. Yani **belge 1'in bulgusu doğrudan buraya bağlanıyor:** dağılım dışında sadece
doğruluk değil, skorun anlamı da kayboluyor. Bu, projede kurulabilecek en güçlü
teknik bağlantılardan biri.

---

## 3. Asıl yıkıcı mesele: taban oran (base rate)

Bu, projenin etik ve pratik omurgası. Bir örnekle gidelim.

**Varsayımlar:**
- Elinde 10.000 görüntü var.
- Gerçekte **%1'i** üretilmiş: 100 sahte, 9.900 gerçek.
- Dedektörün **çok iyi**: sahtelerin %95'ini yakalıyor (TPR = %95) ve gerçeklerin
  sadece %5'ine yanlışlıkla "sahte" diyor (FPR = %5).

**Hesap:**

| | Sayı |
|---|---|
| Doğru yakalanan sahte (gerçek alarm) | 100 × 0,95 = **95** |
| Yanlışlıkla sahte denen gerçek (yanlış alarm) | 9.900 × 0,05 = **495** |
| **Toplam alarm** | **590** |
| **Alarmların doğruluk oranı (precision)** | 95 / 590 = **%16** |

**Okuması:** Sistem "sahte" dediğinde **%84 olasılıkla yanılıyor.** Ve bu, "%95 doğru,
%5 yanlış" gibi kulağa mükemmel gelen bir dedektörle.

Sebep: gerçek görüntüler sahte olanlardan **99 kat fazla**. Küçük bir yanlış alarm oranı,
büyük bir havuza uygulandığında ezici sayıda yanlış alarm üretiyor. Bu etkiye
**taban oran yanılgısı** (base rate fallacy) denir; tıbbi tarama testlerinde de aynı
şeydir (nadir hastalık + iyi test = çok sayıda yanlış pozitif).

**FPR'yi düşürünce ne oluyor:**

| FPR | Yanlış alarm | Toplam alarm | Precision |
|---|---|---|---|
| %5,0 | 495 | 590 | %16 |
| %1,0 | 99 | 194 | %49 |
| %0,5 | 49 | 144 | %66 |
| %0,1 | 10 | 105 | %90 |

İşte **belge 1'de neden "TPR@FPR=%1" ölçütünü öne çıkardığımız** bu tablo. Gerçek
kullanımda önemli olan "doğruluk" değil, **düşük yanlış alarm oranında kaç sahte
yakalandığı.**

**Ve etik boyut:** Yanlış pozitifin bedeli soyut değil. Gerçek bir fotoğrafa "sahte"
demek, onu çeken ya da paylaşan **gerçek bir insanı** yalancı durumuna düşürmek demek.

---

## 4. "Adli bilişim / delil" iddiası neden savunulamaz

Bir yöntemin yargı sürecinde delil olarak işe yaraması için beklenenler kabaca şunlar:

| Beklenti | Projede durum |
|---|---|
| **Belgelenmiş hata oranı** | Ölçebiliriz — ama sadece test ettiğimiz üreticiler ve bozulmalar için. Yeni bir üreticide hata oranımız *bilinmiyor* (belge 1) |
| **Kalibre edilmiş, anlamı tanımlı skor** | Düzeltilebilir ama OOD'de yine çöküyor (§2) |
| **Tekrarlanabilirlik ve bağımsız doğrulama** | Bu proje ölçeğinde bağımsız doğrulama yok |
| **Alanda kabul görmüş yöntem olması** | Bu alan hızla değişiyor; "yerleşik yöntem" henüz yok |
| **Delil zinciri (chain of custody)** | Yazılımın işi değil. Dosyanın değiştirilmediğini garanti etmek ayrı bir süreç — özet (hash), zaman damgası, kayıt tutma, usul |

Ayrıca **adli bilişim Türkiye'de usule ve bilirkişiliğe bağlı bir faaliyet alanı.** Bu
ölçekte bir yazılım bu usulü karşılamaz — karşılaması da beklenmez.

**Kapsam riski:** "Adli bilişim platformu" dersen şu sorular kaçınılmaz olur:
*"Yanlış pozitif oranınız nedir? Skorunuz kalibre mi? Hangi üreticilerde geçerli?
Model Midjourney'de %58 yapıyorsa nasıl delil sayılacak?"* Bu soruların hepsinin cevabı
aslında **projenin bulgusu** — ama iddiayı büyük kurduysan bu cevaplar seni çürütür,
kapsamı doğru kurduysan seni destekler.

**İşin güzel tarafı:** İddiayı düşürmek projeyi küçültmüyor. Aynı yazılım, aynı deneyler,
aynı PDF raporu kalıyor. Sadece **ne olduğu konusunda dürüst** oluyor — ve metodolojik
titizlik tam olarak bu demek.

---

## 5. Ne diyeceğiz: dil değiştirme tablosu

| ❌ Kurmayacağımız cümle | ✅ Kuracağımız cümle |
|---|---|
| "Adli bilişim platformu" | "Görsel doğrulama yardımcısı" / "üretken model izi ön değerlendirme aracı" |
| "Delil niteliği taşıyıp taşımadığını kanıtlar" | "İnsan incelemesi için şüpheli içerikleri önceliklendirir" |
| "%96,4 Sahte" | "Üretken model izi şüphesi: **yüksek** (skor 0,96 · ölçülen çalışma aralığı: SD 1.5, SDXL · bu üreticiler dışında güvenilirlik ölçülmedi)" |
| "Adli İnceleme Raporu" | "Teknik Ön Değerlendirme Özeti" |
| "Mahkemelerde ve siber güvenlikte kullanılabilir" | "Haber doğrulama ve içerik moderasyonunda ön tarama aşamasına yardımcı olabilir" |
| "Sahte bölgeleri gösterir" | "Modelin kararında etkili olan bölgeleri gösterir" (bkz. belge 2 §9) |
| "Kesin tespit" | "Şüphe skoru" |

**Proje adı:** "DeepShield" bir araç adı olarak kalabilir, sorun değil. Değişecek olan
**alt başlık**. Örnek:

```
❌ DeepShield: GenAI Görsel Adli Bilişim Platformu

✅ DeepShield: Üretken Model İzi Tespitinde Çapraz-Üretici Genelleme ve
   Bozulma Dayanıklılığının Ölçülmesi
```

İkincisi daha az havalı, ama **tam olarak yaptığın şeyi** söylüyor ve savunması kolay.
Proje başlığının işi etkilemek değil, kapsamı doğru ilan etmek.

---

## 6. PDF raporu nasıl değişir

Rapor kalıyor — demo gücü yüksek, tut. Ama her rapora **zorunlu bir sınırlar bölümü**
ekliyoruz. Raporun iskeleti:

```
TEKNİK ÖN DEĞERLENDİRME ÖZETİ
-----------------------------
Dosya: ornek.jpg · 1024x1024 · JPEG (tahmini kalite ~72)
Tarih: 2026-10-22 14:31 · Dosya özeti (SHA-256): a3f1...

SONUÇ
  Üretken model izi şüphesi: YÜKSEK
  Skor: 0,96  (kalibre edilmiş, sıcaklık ölçeklendirme ile)
  Karar eşiği: 0,78  (yanlış alarm oranı %1 olacak şekilde seçildi)

MODELİN ÖLÇÜLEN ÇALIŞMA ARALIĞI
  Eğitildiği üreticiler: SD 1.5, SDXL, StyleGAN2
  Bu üreticilerde ölçülen başarım: AUROC 0,97
  Eğitimde görülmeyen üreticilerde ölçülen başarım: AUROC 0,61-0,73
  Bu dosya ~kalite 72 JPEG; bu seviyede ölçülen başarım düşüşü: 0,97 -> 0,88

SINIRLAR (OKUNMASI ZORUNLU)
  - Bu çıktı bir delil değil, bir önceliklendirme sinyalidir.
  - Sistem yeni veya bilinmeyen bir üretken modelle oluşturulmuş içerikte
    güvenilir değildir; ölçülmüş düşüş yukarıda verilmiştir.
  - Düşük kaliteli, yeniden boyutlandırılmış veya ekran görüntüsü olan
    dosyalarda güvenilirlik azalır.
  - Nihai karar insan incelemesine aittir.

İLGİ HARİTASI
  [Grad-CAM görseli] — modelin kararında etkili olan bölgeler
  (üretilmiş içerikte tüm görüntü sentetiktir; harita "sahte bölge" göstermez)
```

Bu rapor, "%96,4 sahte" yazan rapordan **daha etkileyici** — çünkü sınırları açıkça
ortaya koyuyor.

---

## 7. Bu belgenin sınırları

- §3'teki sayılar **hesap örneği**: varsayılan TPR/FPR değerleriyle yapılmış aritmetik.
  Aritmetik doğru, ama gerçek TPR/FPR'yi projede sen ölçeceksin. Taban oran olarak
  seçilen %1 de bir varsayım — gerçek oran uygulama bağlamına göre değişir.
- §4'teki delil beklentileri **genel çerçeve** olarak yazıldı; belirli bir hukuk
  düzenlemesine atıf yapılmadı ve yapılmamalı. Hukuki iddia kurmaya hiç girmiyoruz.
- §2'deki kalibrasyon literatürü künyesiz; atıf gerekiyorsa kaynak doğrulanacak.
