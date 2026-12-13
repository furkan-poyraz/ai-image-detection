# 2 — Frekans analizi: "verilmiş yöntem" değil, "test edilecek hipotez"

> **Ne anlatıyor:** FFT / frekans alanı analizinin ne olduğunu, neden GAN'larda işe
> yaradığını, difüzyon modellerinde ve WhatsApp'tan geçmiş görsellerde neden zayıfladığını
> sıfırdan anlatır; ve bu zayıflığın nasıl projenin **ikinci deney eksenine** çevrileceğini
> gösterir.
> **Tarih:** 2026-10-22

---

## Tek cümlede

`deepshield_proje_detayi.md` frekans izlerini **kesin bir kanıt** gibi anlatıyor; doğrusu
şu: frekans izi bazı üreticilerde güçlü, bazılarında zayıftır ve **sıradan bir JPEG
sıkıştırması onu büyük ölçüde siler**. O yüzden FFT modülünü "kullandığımız yöntem" diye
değil, **"doğru mu diye ölçtüğümüz hipotez"** diye kurmalıyız — bu, projeyi zayıflatmaz,
ikinci bir deney ekseni kazandırır.

---

## 1. En baştan: frekans alanı ne demek

Bir görüntü aslında bir sayı tablosudur: her pikselin parlaklığı.

Fourier'in fikri şu: **her görüntü, farklı frekanslardaki dalga desenlerinin toplamı
olarak yazılabilir.** Dalga deseni derken, açık-koyu-açık-koyu diye tekrarlayan çizgili
desenler:

```
düşük frekans:   ████████░░░░░░░░████████░░░░░░░░   (yavaş değişen, geniş)
yüksek frekans:  █░█░█░█░█░█░█░█░█░█░█░█░█░█░█░█░   (hızlı değişen, ince)
```

- **Düşük frekanslar** = görüntünün genel parlaklığı, büyük şekiller, yumuşak geçişler.
  Gözlerini kıstığında gördüğün bulanık hâl.
- **Yüksek frekanslar** = ince detay, kenarlar, doku, gürültü. Saç telleri, kumaş dokusu,
  sensör gürültüsü.

**2B FFT** (Fast Fourier Transform) bir görüntüyü alıp "hangi frekanstan ne kadar var"
tablosunu verir. Buna **güç spektrumu** (power spectrum) denir. Görselleştirirken
genelde şöyle çizilir:

```
        yüksek frekans (ince detay)
              ^
    +---------+---------+
    |         |         |
    |      merkez: DC   |   <- merkez = ortalama parlaklık (sıfır frekans)
    |    (0 frekans)    |   <- merkezden uzaklık = frekans büyüklüğü
    |         |         |   <- merkeze göre açı = desenin yönü
    +---------+---------+
```

**Doğal fotoğrafların spektrumu nasıl görünür?** Pürüzsüz. Merkezde çok enerji, dışa
doğru düzgün bir azalma. Keskin tepeler, noktalar, ızgaralar yok. Doğal sahneler
istatistiksel olarak böyle davranır.

---

## 2. GAN'larda frekans izi neden işe yaradı

GAN'lar (ve genel olarak eski üretken ağlar) görüntüyü küçükten büyüğe doğru kurar:
4×4 -> 8×8 -> 16×16 -> ... -> 512×512. Bu büyütme işlemine **upsampling** denir ve
klasik yöntemi (transposed convolution / nearest-neighbor) **periyodik bir yan etki**
bırakır: dama tahtası deseni (*checkerboard artifact*).

Periyodik = düzenli tekrarlayan. Ve işin püf noktası şu:

> **Uzamsal alanda periyodik olan bir şey, frekans alanında keskin bir tepe olarak görünür.**

Yani spektrumda, doğal fotoğrafta asla olmayacak **noktasal parlak tepeler** çıkar —
genellikle büyütme çarpanıyla ilişkili, tahmin edilebilir yerlerde. Tek bir görüntüde
gürültüye karışabilir; ama **binlerce görüntünün spektrumunu ortalarsan** desen apaçık
ortaya çıkar. Buna üreticinin *spektral parmak izi* denir.

Bu gözlem 2019-2020 civarında bir tespit hattı başlattı ve gerçekten iyi çalıştı:
piksellere bakmayan, sadece spektruma bakan basit sınıflandırıcılar GAN görüntülerini
neredeyse kusursuz ayırabiliyordu.

> ⚠️ **Künye uyarısı:** Bu alandaki öncü makaleler var (frekans analizi + GAN tespiti
> üzerine 2019-2020 çalışmaları) ama bu belgede **doğrulanmış bir atıf vermiyorum**.
> Rapor yazarken kaynağı kendin bulup doğrulamalısın.

---

## 3. Difüzyon modellerinde neden farklı

Difüzyon modelleri görüntüyü başka türlü üretir: saf gürültüden başlayıp **adım adım
gürültüyü azaltarak** (denoising) görüntüye yakınsar. Modern olanların çoğu bunu
"gizli uzayda" (latent space) yapar, sonra bir **çözücü ağ** (VAE decoder) gizli
temsili piksellere çevirir.

Sonuç olarak:

- Eski tarz dama deseni **ya yok ya çok daha zayıf**.
- Yine de bir iz var — ama izi bırakan yer farklı: çoğunlukla son çözücü ağ, örnekleme
  adım sayısı, kullanılan sampler. Yani iz **modele ve ayarlara göre değişiyor**.
- Bu yüzden "difüzyonun frekans izi şudur" diye tek bir cümle kurulamıyor. **Belge 1'deki
  çapraz-üretici problemi tam olarak burada doğuyor.**

Literatürde difüzyon çıktılarını tespit için farklı bir fikir de var: görüntüyü difüzyon
modeliyle "geri sarıp" tekrar üretmek ve **yeniden üretim hatasına** bakmak — üretilmiş
görüntüler kendilerine daha yakın yeniden üretiliyor. Mantıklı bir hat ama hesaplama
maliyeti yüksek; opsiyonel bir ek olabilir, çekirdek olmamalı.
(Bu da **künyesi doğrulanmamış** bir hat; kaynağını bulup kontrol etmelisin.)

---

## 4. Ve asıl sorun: JPEG frekans izini siliyor

Bu kısım projenin en önemli teknik içgörüsüdür.

**JPEG nasıl çalışır (basitçe):**

1. Görüntüyü 8×8 piksellik bloklara böler.
2. Her bloğa DCT uygular — yani bloğu frekans bileşenlerine ayırır. (FFT'nin kuzeni.)
3. **Yüksek frekans katsayılarını kabalaştırır veya sıfırlar.** Çünkü insan gözü ince
   detay kaybını fark etmez. Sıkıştırma kazancının büyük kısmı buradan gelir.
4. Kalanı kodlar.

Şimdi iki cümleyi yan yana koy:

- Üreticinin parmak izi **yüksek frekanslarda** yaşıyor.
- JPEG tam olarak **yüksek frekansları atıyor**.

**Sonuç: JPEG, aradığımız kanıtı imha ediyor.** Kalite düştükçe (q=90 -> 70 -> 50 -> 30)
imha artıyor.

Dahası JPEG'in kendisi 8×8 bloklu bir yapı dayatıyor; bu da spektrumda **kendi periyodik
izini** bırakıyor. Yani bir yandan aradığın sinyal siliniyor, bir yandan üstüne başka bir
periyodik desen biniyor.

**Aynı etkiyi yapan diğer işlemler:**

| İşlem | Ne yapıyor |
|---|---|
| **Yeniden boyutlandırma** | Küçültme bir alçak-geçiren filtredir: yüksek frekansı siler. Ayrıca izin bulunduğu frekans konumunu kaydırır |
| **Ekran görüntüsü** | Ekranda yeniden çizim + yeni bir sıkıştırma. İki kat bozulma |
| **Sosyal medya / mesajlaşma** | Sunucu tarafında otomatik küçültme + yeniden sıkıştırma (+ bazen keskinleştirme). WhatsApp, Instagram, X hepsi yapıyor |
| **Bulanıklık / gürültü** | Doğrudan yüksek frekansı değiştirir |
| **Ekran fotoğrafı (telefonla ekrana çekmek)** | Moiré deseni ekler, tamamen yeni bir frekans kaynağı |

**Pratik anlamı:** İnternette gördüğün hiçbir görüntü "ham" değil. Hepsi en az bir kez
yeniden boyutlandırılmış ve sıkıştırılmış. Yani laboratuvar koşulunda %99 yapan bir
frekans dedektörü, gerçek bir WhatsApp görselinde %60'a düşebilir. Bu bir ihtimal değil,
beklenen davranış.

---

## 5. O yüzden: hipotez olarak kur

"FFT kullanacağız" demek yerine, yazıya dökülebilir **hipotezler** kur. Her biri ayrı bir
deney ve her biri ayrı bir grafik:

| # | Hipotez | Nasıl test edilir | Olası sonuç |
|---|---|---|---|
| **H1** | Frekans özellikleri, aynı dağılımda (IID) piksel-tabanlı modele ek değer katar | Aynı veride üç model: sadece piksel / sadece frekans / ikisi birlikte | Katkı küçük olabilir — piksel modeli zaten iyi |
| **H2** | Frekans özellikleri **çapraz-üreticide** piksel modelinden daha iyi genelliyor | Belge 1'deki N×N matrisini her üç model için ayrı çıkar | Asıl ilginç soru bu |
| **H3** | Her iki yaklaşım da JPEG kalitesi düştükçe bozulur; **frekans tabanlı olan daha hızlı bozulur** | Bozulma eksenini uygula (§6) | Mantık bunu söylüyor, ölçüp göstermek lazım |
| **H4** | Eğitimde bozulma artırımı (augmentation) yapmak dayanıklılığı artırır, bedeli IID doğruluğundan küçük bir kayıp | Artırımlı / artırımsız eğit, ikisini de bozulmuş testte ölç | Klasik ödünleşim; ölçmek değerli |

Bu dört hipotez, projenin deney tasarımının iskeleti. Hepsinin cevabı "hayır" çıksa bile
proje tamamlanmış olur — çünkü **soru soruldu ve ölçümle cevaplandı**.

---

## 6. İki eksenli matris: üretici × bozulma

Belge 1'de **üretici** ekseni vardı. Şimdi ikinci eksen ekliyoruz: **son-işlem bozulması**.

Bozulma listesi (test anında uygulanacak):

```
temiz (bozulma yok)
JPEG q=90
JPEG q=70
JPEG q=50
JPEG q=30
yeniden boyutlandırma 0.5x
yeniden boyutlandırma 0.25x
Gauss bulanıklığı (sigma=1)
Gauss gürültüsü
"sosyal medya" zinciri: küçült + JPEG q=70 + hafif keskinleştir
ekran görüntüsü benzetimi: yeniden ölçekle + yeniden sıkıştır
```

Matris şöyle görünür (tek bir dedektör için, AUROC değerleri):

| Bozulma \ Test Edilen Üretici | SD 1.5 | FLUX | Midjourney | GAN |
|---|---|---|---|---|
| **temiz** | 0.98 | 0.64 | 0.61 | 0.55 |
| **JPEG q=90** | 0.95 | 0.61 | 0.59 | 0.54 |
| **JPEG q=70** | 0.88 | 0.57 | 0.55 | 0.52 |
| **JPEG q=50** | 0.79 | 0.54 | 0.53 | 0.51 |
| **yeniden 0.5x** | 0.74 | 0.53 | 0.52 | 0.50 |
| **sosyal medya** | 0.71 | 0.52 | 0.51 | 0.50 |

> ⚠️ **Yine temsilî sayılar.** Gerçeğini sen ölçeceksin.

**Bu tablodan çıkan cümleler (projenin bulguları):**

- *"Dedektör kendi üreticisinde bile JPEG q=50'de 0.98'den 0.79'a düşüyor."*
- *"Üretici değişimi ve bozulma etkileri birleşince performans rastgele seviyeye iniyor."*
- *"En yıkıcı tek bozulma yeniden boyutlandırmaydı, JPEG değil."* (ya da tersi — ölçüm söyler)

Bunu **ısı haritası** olarak çizersen (kırmızıdan yeşile) tek bir görselde tüm projenin
ana bulgusunu sunabilirsin. Sunumda en çok işe yarayacak slayt budur.

---

## 7. Deney tasarımında kritik ayrım: test-anı mı, eğitim-anı mı

Bu ayrımı karıştırmak en yaygın hata. İki ayrı şey:

**A) Bozulmayı sadece testte uygula.**
Amaç: dedektörün **kırılganlığını ölçmek**. Model temiz veriyle eğitilmiş, bozulmuş veriyi
hiç görmemiş. Düşüş ne kadar? -> Bu §6'daki matris.

**B) Bozulmayı eğitime de ekle (veri artırma).**
Amaç: kırılganlığı **düzeltmeye çalışmak**. Model eğitimde rastgele JPEG/boyut/bulanıklık
görür, böylece kırılgan yüksek-frekans kısayoluna tutunamaz.

Doğru sıra: **önce A, sonra B.** Önce problemi ölç, sonra çözümü dene, sonra iki matrisi
yan yana koy ve farkı göster. Projenin anlatısı bu akıştan doğar:

```
1. Dedektör kurdum, IID'de %98 aldım.          (herkesin yaptığı yer)
2. Üretici değiştirince %61'e düştü.            (belge 1 — kimsenin yapmadığı yer)
3. JPEG'den geçirince kendi üreticisinde de düştü.  (belge 2 — ikinci eksen)
4. Artırma + çoklu üretici eğitimiyle şu kadarını geri kazandım.  (müdahale)
5. Geri kazanamadığım kısmı ve nedenini dürüstçe raporladım.      (sınırlar)
```

---

## 8. Neden bu eksen Colab kredisi yakmıyor

Kritik pratik nokta:

- **Eğitim pahalıdır.** Model ağırlıklarını güncellemek, veriyi onlarca tur dolaşmak demek.
- **Çıkarım (inference) ucuzdur.** Eğitilmiş modeli bir görüntüye uygulamak tek bir ileri
  geçiş. Eğitimin yüzlerce katı daha hızlı.

§6'daki matris **saf çıkarım**: modeli bir kez eğitiyorsun, sonra 11 bozulma × 4 üretici =
44 kez sadece test ediyorsun. Bozulmaları üretmek de CPU işi (OpenCV / Pillow ile JPEG
kaydet-yükle, yeniden boyutlandır) — GPU bile gerekmiyor.

Yani **bu belgedeki tüm ikinci eksen, toplam GPU bütçesinin çok küçük bir kısmını harcar.** Bozulmaya dayanıklılık ekseninin çapraz-üretici matrisle birleştirilmesi tam olarak bu yüzden mantıklıdır.

---

## 9. Grad-CAM hakkında kısa not

`deepshield_proje_detayi.md` Grad-CAM'i (modelin kararında hangi bölgelerin etkili
olduğunu gösteren ısı haritası) açıklanabilirlik katmanı olarak koyuyor. Demo için
değerli — tut. Ama iki uyarıyla:

1. **Grad-CAM "sahte bölgeyi" göstermez.** Modelin *dikkat ettiği* bölgeyi gösterir.
   Bunlar aynı şey değil. AI-üretilmiş bir görüntüde **tüm görüntü** üretilmiştir, yani
   "sahte bölge" diye bir şey yok. Isı haritasını "kanıt" olarak sunmak yanlış olur.
2. **Tersine, teşhis aracı olarak çok işe yarar.** Model arka plana, logoya, köşedeki
   filigrana bakıyorsa -> kısayol öğrenmiş (belge 1 §3). Grad-CAM bunu yakalamanın en
   kolay yolu. Proje analizine "kısayol öğrenme kanıtı" olarak koyarsan değeri artar.

---

## 10. Bu belgenin sınırları

- §2 ve §3'teki frekans izi anlatımı **mekanizma düzeyinde doğru ama künyesiz**. Hiçbir
  makale adı/yazarı uydurulmadı; atıf gerektiğinde kaynak bulup doğrulanacak.
- §4'teki "JPEG izi siler" ifadesi mekanizma olarak sağlam (JPEG tanımı gereği yüksek
  frekansı atar) ama **ne kadar sildiği ölçülmemiş** — projenin işi tam olarak bunu ölçmek.
- §6'daki tüm sayılar temsilî.
- Bozulma listesi (§6) bir öneri; veri turu ve ilk denemelerden sonra kısalabilir veya
  genişleyebilir.
