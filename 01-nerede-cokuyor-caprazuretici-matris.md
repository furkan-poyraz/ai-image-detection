# 1 — "Tespit ediyorum" değil, "nerede çöküyor": çapraz-üretici genelleme

> **Ne anlatıyor:** Deepfake / AI-görüntü tespiti projesinin katkı iddiasının neden
> yüksek bir doğruluk oranı değil, **bir genelleme ölçümü** olması gerektiğini
> sıfırdan anlatır.
> **Tarih:** 2026-10-22

---

## Tek cümlede

Dedektör "sahtelik" diye soyut bir şey öğrenmez; **eğitildiği üreticinin parmak izini**
öğrenir. Bu yüzden tek bir veri kümesinde ölçülen %97 doğruluk projenin *sonucu* değil,
*başlangıç noktasıdır*. Sonuç, o %97'nin **başka bir üreticide kaça düştüğünü** gösteren
tablodur.

---

## Kavram: "Çapraz-üretici genelleme" ne demek?

İngilizcedeki karşılığı **cross-generator generalization** olan bu kavram iki kelimeden
oluşur:

- **Genelleme (*generalization*):** Bir makine öğrenmesi modelinin yalnızca eğitimde
  gördüğü örnekleri ezberlemesi değil, eğitim sırasında **hiç görmediği yeni verilerde**
  de doğru karar verebilmesidir.
- **Çapraz-üretici (*cross-generator*):** Modeli eğittiğin yapay zekâ görüntü üreticisinden
  **farklı bir üreticinin** çıktılarıyla sınamaktır (örneğin *Stable Diffusion 1.5* ile
  eğitip *Midjourney*, *FLUX* veya bir *GAN* çıktısını test etmek).

İkisi birleştiğinde **çapraz-üretici genelleme** şu anlama gelir:

> **Bir dedektörün, eğitimde hiç görmediği başka bir yapay zekâ üreticisi tarafından
> üretilmiş görselleri de gerçek fotoğraflardan doğru ayırt edebilme başarısıdır.**

Bunu netleştirmek için iki durumu ayırmak gerekir:

| Durum | Ne yapılır? | Neyi ölçer? |
|---|---|---|
| **Aynı üretici içi (*in-generator* / IID)** | Aynı üreticinin çıktılarından ayrılan test setinde ölçüm | Modelin eğitimdeki üretici parmak izini ne kadar öğrendiğini |
| **Çapraz-üretici (*cross-generator* / OOD)** | Eğitimde hiç yer almayan farklı bir üreticide ölçüm | Modelin gerçek hayatta **yeni çıkan veya başka mimariye sahip** modellerde ayakta kalıp kalmadığını |

Bu kavram iki düzeyde zorlaşır:
1. **Aynı aile içi geçiş:** Örneğin *Stable Diffusion 1.5* $\to$ *SDXL* gibi yakın mimarilerde
   bazı frekans/doku izleri benzer kalabildiği için düşüş görece daha yumuşak olabilir.
2. **Mimariler arası geçiş:** Örneğin *Difüzyon* $\to$ *GAN* veya akış-tabanlı (*flow-matching*)
   yeni bir mimariye geçildiğinde üreticinin bıraktığı parmak izi kökten değişir;
   gerçek çapraz-üretici genelleme gücü asıl burada ortaya çıkar.

---

## 1. En baştan: "dedektör" dediğimiz şey ne

Yapacağımız şeyin özü iki sınıflı (binary) bir sınıflandırıcı:

```
girdi: bir görüntü  ->  çıktı: tek bir sayı, örn. 0.93
                        (0'a yakın = gerçek, 1'e yakın = üretilmiş)
```

Eğitimi şöyle işler:

1. **Veri.** Etiketli bir yığın görüntü: 50.000 gerçek fotoğraf + 50.000 Stable Diffusion çıktısı.
2. **Model.** Önceden eğitilmiş bir görüntü modeli alırsın (EfficientNet, ViT, Swin — fark etmez).
   Bu model ImageNet gibi büyük bir kümede "görüntüden anlamlı özellik çıkarmayı" zaten öğrenmiş.
3. **İnce ayar (fine-tune).** Son katmanını iki çıkışlı yaparsın ve modeli kendi verinle
   birkaç tur eğitirsin. Sıfırdan eğitim yok — bu yüzden ucuz, Colab'da saatler sürer.
4. **Bölme.** Veriyi üçe ayırırsın: %80 eğitim, %10 doğrulama (hiperparametre seçimi),
   %10 test (son ölçüm).
5. **Ölçüm.** Test kümesinde doğruluk: %97.

Buraya kadar her şey standart. 2-3 günlük iş ve her yıl onlarca öğrenci bunu yapıyor.
**Sorun tam buradan sonra başlıyor.**

---

## 2. O %97 neyin ölçüsü? "Aynı dağılım" tuzağı

Dikkat et: test kümesi, eğitim kümesiyle **aynı yığından** ayrıldı. Aynı gerçek fotoğraf
kaynağı, aynı üretken model, aynı çözünürlük, aynı dosya biçimi, aynı promptlar.

Buna literatürde **IID** denir: *independent and identically distributed* — "bağımsız ve
aynı dağılımdan". Yani test, eğitimin kopyası gibi bir şey.

İki benzetme:

> **Benzetme 1 — çıkmış sorular.** Öğrenciye sadece 2024 sorularını çözdürdün, sonra
> sınavda 2024 sorularının birkaçını tekrar sordun. 97 aldı. Bu not öğrencinin konuyu
> bildiğini mi gösteriyor, yoksa o soruları bildiğini mi? Ayırt edemezsin — ta ki yeni
> soru sorana kadar.

> **Benzetme 2 — el yazısı.** Tek bir kişinin el yazısıyla eğitilmiş bir okuma modeli
> o kişide mükemmeldir. Başka birinin yazısı geldiğinde çöker. Model "yazı okumayı"
> öğrenmedi, "o kişinin yazısını" öğrendi.

Deepfake tespitinde "yeni soru" = **başka bir üretken model**. Stable Diffusion'da
eğitilmiş dedektöre Midjourney çıktısı göstermek, modeli hiç görmediği bir el yazısıyla
sınamaktır.

---

## 3. Model aslında neyi öğreniyor? (kısayol öğrenme)

Model "sahtelik" kavramına değil, verideki **en kolay ayırt edici sinyale** tutunur.
Buna **kısayol öğrenme** (shortcut learning) denir. Klasik örnek: kurt ile husky'yi
ayırt etmeyi öğrenen bir modelin aslında arka plandaki **karı** öğrenmiş olması —
çünkü eğitimdeki kurt fotoğraflarının çoğu karlı ortamdaydı.

Bizim problemde modelin tutunabileceği kısayollar:

| Kısayol | Nasıl oluşur | Neden sorun |
|---|---|---|
| **Üreticiye özgü doku / ızgara izi** | Üretken modelin iç yapısı periyodik iz bırakır | Başka üreticide iz farklı -> çöküş |
| **Çözünürlük ve dosya biçimi** | Gerçekler 512×512 JPEG, sahteler 1024×1024 PNG ise | Model "PNG = sahte" öğrenir. Felaket. |
| **Renk istatistikleri** | Üretilmiş görüntüler sistematik olarak daha doygun / pürüzsüz olabilir | Hafif bir son-işlem bunu siler |
| **İçerik farkı** | Gerçekler yüz veri kümesinden, sahteler `"a photo of a woman"` promptundan | Model kompozisyonu öğrenir, sahteliği değil |
| **Kaynak farkı** | Gerçekler bir siteden, sahteler başka bir depodan indirildi | Model "hangi boru hattından geçmiş" sorusunu çözer |

**Kritik sonuç:** Modelin %97 aldığı testte bu kısayollar da aynen mevcuttu. Yani %97,
kısayolun ne kadar işe yaradığının ölçüsü olabilir — gerçek tespit yeteneğinin değil.
Bunu ayırt etmenin **tek** yolu dağılım dışı (OOD, *out-of-distribution*) test yapmaktır.

---

## 4. Çapraz-üretici matris nedir

Fikir çok basit: **birden fazla üreticiyle ayrı ayrı eğit, hepsinde ayrı ayrı test et.**
Sonuçları bir tabloya yaz.

- **Satır:** modelin *eğitildiği* üretici
- **Sütun:** modelin *test edildiği* üretici

```
                        TEST EDİLDİĞİ ÜRETİCİ
                 SD 1.5   SDXL    FLUX   Midjourney   GAN
EĞİTİLDİĞİ   +-----------------------------------------------
  SD 1.5     |  0.98 *   0.91    0.64      0.61      0.55
  SDXL       |  0.93     0.97 *  0.72      0.68      0.54
  FLUX       |  0.70     0.76    0.98 *    0.73      0.52
  Midjourney |  0.66     0.71    0.75      0.96 *    0.51
```

> ⚠️ **Bu sayılar temsilîdir** — nasıl bir tablo çıkacağını göstermek için uydurulmuştur,
> gerçek ölçüm değildir. Gerçek sayıları projede sen üreteceksin.

**Tablo nasıl okunur:**

- **Köşegen (\*):** IID durum. Hep yüksek. "Aynı soruyu sordum" hâli.
- **Köşegen dışı:** OOD durum. Asıl bilgi burada. Düşüş ne kadar sert?
- **0.50 civarı = yazı tura.** Yukarıdaki GAN sütunu bunu gösteriyor: difüzyonla eğitilmiş
  dedektör GAN karşısında hiçbir şey bilmiyor, rastgele tahminden iyi değil.
- **Asimetri önemli.** Belki SDXL'de eğitmek SD 1.5'te eğitmekten daha iyi genelliyor.
  Bu, "hangi üreticiyle eğitmek daha iyi" diye savunulabilir bir bulgu demektir.

Bu tablo tek başına şu cümleyi kurmanı sağlar:

> *"Benzer projelerde bildirilen %95+ doğruluk, dedektörün eğitildiği üreticiye özgüdür.
> Aynı dedektör, eğitimde görmediği bir üreticide %61'e düşüyor; mimari ailesi değiştiğinde
> (difüzyon -> GAN) %55 ile rastgele tahmin seviyesine iniyor."*

Bu bir **ölçüm**. Doğru yapılırsa kimse itiraz edemez. Yeni mimari icat etmedin,
ama gerçek ve işe yarar bir şey ölçtün. Sonuç "kötü" çıksa bile proje başarısız olmaz:
"dedektörler başka üreticilere genellemiyor" bulgusu, tek kümede "%97 yaptı" iddiasından
daha değerli ve daha savunulabilirdir.

---

## 5. Matrisi çıkardıktan sonra ne yapılır (iyileştirme ekseni)

Matris problemi gösterir. Projenin ikinci yarısı "düzeltmeyi dene" aşamasıdır.
Denenecekler, ucuzdan pahalıya:

| Deneme | Fikir | Maliyet |
|---|---|---|
| **Veri artırma** | Eğitimde JPEG sıkıştırma, yeniden boyutlandırma, bulanıklık ekle — model kırılgan yüksek-frekans kısayoluna tutunmasın | Düşük |
| **Çoklu üretici eğitimi** | Tek üretici yerine 3 üreticiyle eğit | Düşük-orta |
| **Birini dışarıda bırak protokolü** | *leave-one-generator-out*: N−1 üreticiyle eğit, kalan 1'inde test et. "Hiç görmediği üreticide ne yapıyor" sorusunun temiz cevabı | Orta |
| **Frekans özellikleri** | Piksel yerine / yanında frekans alanı bilgisi kullan | Orta -> **belge 2** |
| **Genel amaçlı özellikler** | Büyük bir görü modelinin (örn. CLIP) donmuş özellikleri + üstüne basit sınıflandırıcı. Hipotez: daha iyi genelleyebilir, çünkü üreticiye özgü ize aşırı uyum yapmaz | Düşük (eğitim yok, sadece özellik çıkarımı) |
| **Eşik kalibrasyonu** | Skorun anlamını düzelt | Çok düşük -> **belge 3** |

Son satırdaki "genel amaçlı özellikler" fikri literatürde çalışılmış bir hat — ama bu
belgede **doğrulanmış bir künye vermiyorum**; projeye girerken kaynağı bulup okumalısın.

---

## 6. Hangi sayıyı rapor edeceksin (bu kısmı çoğu proje yanlış yapıyor)

**Doğruluk (accuracy) tek başına kötü bir ölçüttür.** Nedeni: bir eşiğe bağlıdır (örn.
"skor > 0.5 ise sahte de") ve sınıflar dengesizse yanıltır. 100 görüntünün 1'i sahteyse,
"hepsi gerçek" diyen aptal bir model %99 doğruluk alır.

Kullanman gerekenler:

- **AUROC (kısaca AUC).** Eşikten bağımsız. Anlamı: "rastgele bir sahte görüntünün skoru,
  rastgele bir gerçek görüntünün skorundan yüksek olma olasılığı." 0.5 = yazı tura,
  1.0 = kusursuz. Matris hücrelerine bunu yaz.
- **TPR@FPR=%1.** Operasyonel ölçüt: "yanlış alarm oranını %1'de tutarsam sahtelerin
  yüzde kaçını yakalarım?" Gerçek kullanıma en yakın sayı.
- **EER** (eşit hata oranı): yanlış kabul ve yanlış ret oranlarının eşitlendiği nokta.
- **3 tohum (seed) ile tekrar** ve **ortalama ± standart sapma**. Tek koşunun sayısı
  gürültülüdür; %64 ile %61 arasındaki fark gürültü olabilir, bunu bilmek zorundasın.

---

## 7. Yapılacaklar — somut kontrol listesi

- [ ] En az 3, ideali 4-5 **farklı üretici**den görüntü içeren veri topla / indir
      (difüzyon ailesinden birkaçı + mutlaka bir GAN + mümkünse ticari bir araç)
- [ ] **Gerçek görüntü kaynağını sabitle.** Tüm üreticiler için aynı gerçek havuzunu kullan —
      yoksa model kaynağı öğrenir (bkz. §3)
- [ ] **Ön-işlemeyi eşitle.** Hepsini aynı çözünürlüğe getir, aynı biçimde kaydet.
      Bu adım atlanırsa tüm matris çöp olur
- [ ] Her üretici için bir dedektör eğit (aynı mimari, aynı hiperparametre, aynı tur sayısı)
- [ ] N×N matrisi AUROC ile doldur, 3 tohumla tekrarla
- [ ] *leave-one-generator-out* protokolünü ekle
- [ ] İyileştirme denemelerini uygula, matrisi yeniden çıkar, **farkı** göster
- [ ] Bozulma eksenini ekle -> **belge 2**
- [ ] Arayüz / demo: görüntü yükle -> skor + ısı haritası + "bu dedektör şu üreticilerde
      eğitildi, dışındakilerde güvenilirliği ölçülmedi" uyarısı

---

## 8. Bu belgenin sınırları

- §4'teki tablodaki sayılar **temsilî**, gerçek ölçüm değil.
- Hangi veri kümesinin gerçekten indirilebildiği pratikte doğrulanmalıdır.
  Üretici çeşitliliği buna bağlı; veri turu yapılmadan §7'deki liste kesinleşmez.
- §5'teki "genel amaçlı özellikler daha iyi genelleyebilir" ifadesi bir **hipotez**;
  bu belgede kaynakla desteklenmiyor.
