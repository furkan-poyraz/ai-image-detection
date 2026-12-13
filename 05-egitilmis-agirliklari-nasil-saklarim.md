# 05 — Soru: "Colab'da eğittim. Ağırlıkları nasıl alırım? Her seferinde yeniden mi eğiteceğim?"

**Tarih:** 2026-10-22

---

## Kısa cevap

**Hayır, bir kere eğitirsin.** Eğitilmiş ağırlık dediğimiz şey sadece bir dosyadır.
İndirirsin, saklarsın, istediğin zaman geri yüklersin. Bir daha eğitmeye gerek yok.

Ama Colab'ın bir tuzağı var ve insanlar emeğini tam orada kaybediyor.

---

## Tuzak: Colab'ın diski siliniyor

Colab'da çalıştığın klasör `/content`. Bu klasör **oturum kapanınca silinir.**

Ne zaman kapanır:
- Sekmeyi kapatırsan
- İnternet koparsa
- Bir süre hiçbir şey yapmazsan (boşta kalma zaman aşımı)
- Colab kendisi oturumu keserse

6 saat eğitim yaptıysan ve ağırlığı `/content` içine kaydettiysen, o 6 saat gitti.
Baştan başlarsın.

**Çözüm: Drive'ı bağla, oraya kaydet.** Drive silinmez.

```python
from google.colab import drive
drive.mount('/content/drive')
CKPT = '/content/drive/MyDrive/deepshield/ckpt'
```

Artık `CKPT` içine yazdığın her şey kalıcı.

---

## İki tür kayıt var, karıştırmamak lazım

### 1. Kullanım ağırlığı
Sadece modelin öğrendiği sayılar. Demo yapmak, test etmek için bu yeter.

```python
torch.save(model.state_dict(), f'{CKPT}/sd15_vitb16_tohum0_best.pt')
```

### 2. Devam ettirme noktası
Eğitimi kaldığı yerden sürdürmek için. İçinde ağırlıkların yanı sıra optimizer
durumu, kaçıncı turda olduğun gibi bilgiler de var.

```python
torch.save({
    'model': model.state_dict(),
    'optimizer': opt.state_dict(),
    'epoch': epoch,
    'val_auroc': auroc,
}, f'{CKPT}/sd15_vitb16_tohum0_devam.pt')
```

Bunu neden istiyorsun: oturum ortada kesilirse 5. turdan devam edersin, baştan başlamazsın.

---

## En önemli kural: her tur sonunda kaydet

Eğitimin sonunda değil, **her turun sonunda** kaydet. Çünkü oturum her an ölebilir.

İki dosya tut:
- `best.pt` — doğrulama kümesinde en iyi sonucu veren tur
- `last.pt` — en son tur

Eski turların dosyalarını silmezsen Drive dolar. Sadece bu ikisini tut.

**Küçük bir ayrıntı:** Ayarları (model adı, öğrenme oranı vs.) `.pt` dosyasının içine
gömmek yerine yanına ayrı bir `.json` olarak yaz. PyTorch'un yeni sürümleri güvenlik
gereği `.pt` dosyalarını sadece sayı içeriyorsa sorunsuz açıyor; içine sözlük, nesne
koyarsan uğraştırıyor. Ağırlık `.pt`'de, ayarlar `.json`'da — temiz çözüm.

---

## Dosya boyutları

Drive'ın ücretsiz hali 15 GB. Hesabı baştan yap:

| Model | Dosya boyutu (normal) | Dosya boyutu (yarım hassasiyet) |
|---|---|---|
| EfficientNet-B0 | ~21 MB | ~11 MB |
| ViT-Small | ~88 MB | ~44 MB |
| ViT-Base | ~345 MB | ~172 MB |
| Swin-Base | ~350 MB | ~175 MB |

Projede 4 üretici × 3 tekrar = **12 dedektör** olacak.
ViT-Base ile sadece `best.pt` dosyaları: 12 × 345 MB ≈ **4,1 GB**.
`last.pt`'leri de tutarsan 8 GB. Drive'ın yarısı gitti.

Üç çıkış yolu: küçük model seç, yarım hassasiyetle kaydet, ya da sadece `best`'i sakla.

---

## Üç yere yedekle (üçünü de yap)

**1. Google Drive** — birincil yer. Colab doğrudan buraya yazar.

**2. Kendi diskin** — `C:\github\deepshield\ckpt\`. Drive'a bir şey olursa diye.
Bunu atlamayın; iki kopya kuralı.

**3. Hugging Face Hub** — ücretsiz, özel (kimsenin görmediği) depo açabilirsin,
sürüm takibi var. İki faydası: ekiple tek linkten paylaşırsın, demoyu internette
yayınlarsan model oradan çekilir.

**GitHub'a ağırlık koymayı deneme.** Dosya başına 100 MB sınırı var.
Depoda sadece kod, ayar dosyaları ve sonuç tabloları olsun.

---

## Sonrası: demo için Colab'a hiç dönmezsin

Ağırlığı indirdikten sonra modeli kendi bilgisayarında, ekran kartı olmadan
çalıştırabilirsin:

```python
import timm, torch

model = timm.create_model('vit_base_patch16_224', num_classes=2)
model.load_state_dict(torch.load('sd15_vitb16_tohum0_best.pt', map_location='cpu'))
model.eval()
```

`map_location='cpu'` kısmı "ekran kartı yok, işlemciye yükle" demek.

ViT-Base tek bir resim için işlemcide saniyenin altında cevap verir. Yani:
arayüzün, PDF raporun, canlı demon — hepsi senin laptopunda çalışır.
Colab'a sadece **eğitim** için dönersin, o da bir kez.

İstersen modeli `.onnx` biçiminde de dışa verebilirsin. İşlemcide daha hızlı çalışır
ve PyTorch kurulu olmayan yerde de açılır. Demo taşınabilirliği için güzel, şart değil.

---

## En çok iş gören numara: özet dosyalarını sakla

Bu, sorduğun şeyin en işe yarar hali.

Donmuş model yolunda (bkz. `04-model-mi-egitecegiz-script-mi.md`, seviye 3) model
hiç değişmiyor. Yani aynı resimden her zaman aynı sayılar çıkıyor. O zaman bu sayıları
**bir kere** çıkar ve dosyaya yaz:

```python
import numpy as np
np.save('ozet_sd15_egitim.npy', ozetler)   # (10000, 768) -> yaklaşık 30 MB
np.save('etiket_sd15_egitim.npy', etiketler)
```

10.000 resmin özeti sadece ~30 MB. Bunu indirdikten sonra:

- bütün karşılaştırma tablosunu
- bütün eşik denemelerini
- bütün grafikleri

**kendi bilgisayarında, saniyeler içinde** koşarsın. Ekran kartı gerekmez, internet
gerekmez, para gerekmez.

Pratikte şu düzen oluşuyor: geceleri Colab'da eğitim koşar, gündüz kendi makinende
analiz yaparsın. Asıl kazanç kredi değil, **zaman** — deneme yanılmayı beklemeden
yapıyorsun.

---

## Dosya isimlerini şimdi düzene koy

12 dedektör × 11 bozulma × 3 tekrar çok hızlı karmaşaya dönüşüyor.
Baştan bir şablon seç ve bozma:

```
ckpt/
  egitici=sd15__model=vitb16__tohum=0__best.pt
  egitici=sd15__model=vitb16__tohum=0__ayar.json
  egitici=flux__model=vitb16__tohum=0__best.pt
ozet/
  egitici=sd15__bolum=egitim__model=vitb16.npy
sonuc/
  tablo_caprazuretici.csv
  tablo_bozulma.csv
  kayit.csv
```

`kayit.csv` dosyasına her koşuyu bir satır olarak yaz: hangi dosya, hangi ayarla,
hangi tarihte, hangi veriyle üretildi.

Neden önemli: sonuçları raporlarken "bu sayı hangi koşudan geldi" sorusunu kendine
soracaksın. Cevabı yoksa o sayıyı güvenle raporlayamazsın.

---

## Özet

- Ağırlık bir dosyadır. Bir kere eğit, sakla, sonsuza kadar kullan.
- Colab'ın `/content` klasörü silinir. **Drive'a kaydet.**
- Her tur sonunda kaydet, sadece sonda değil.
- Üç yere yedekle: Drive, kendi diskin, Hugging Face.
- Demo kendi bilgisayarında işlemciyle çalışır, Colab gerekmez.
- Donmuş model özetlerini saklarsan analizin tamamını bedava ve çevrimdışı yaparsın.
- Dosya isimlendirmesini baştan düzene koy.
