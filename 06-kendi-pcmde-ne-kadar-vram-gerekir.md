# 06 — Soru: "Kendi bilgisayarımda eğitirsem ne kadar VRAM gerekir?"

**Tarih:** 2026-10-22

---

## Kısa cevap

Önemli olan tek sayı **VRAM** — yani ekran kartının kendi belleği.
İşlemci ve sistem RAM'i değil.

- **4 GB:** küçük modeller olur, büyükleri zorlanır
- **8 GB:** çalışır, sıkışmazsın
- **12 GB:** rahat. Öğrenci için tatlı nokta
- **16 GB ve üstü:** hiç düşünmezsin

Ödünç alacağın bilgisayarda soracağın soru: **"ekran kartı ne, kaç GB VRAM'i var?"**
`nvidia-smi` komutu söyler.

---

## VRAM nereye gidiyor

Eğitim sırasında bellek dört yere bölünüyor:

| Ne | Ne kadar yer tutar |
|---|---|
| Modelin ağırlıkları | Parametre sayısı × 4 bayt |
| Gradyanlar (düzeltme miktarları) | Parametre sayısı × 4 bayt |
| Optimizer'ın tuttuğu iki tampon | Parametre sayısı × 8 bayt |
| **Ara sonuçlar (aktivasyonlar)** | **Parti boyutuyla büyür — genelde en büyük kalem bu** |

İlk üçü sabit. ViT-Base için 86 milyon parametre × 16 bayt ≈ **1,4 GB**.

Dördüncüsü değişken. "Parti boyutu" (batch size) = modele bir seferde kaç resim
verdiğin. 64 resim verirsen 16 resim verdiğinden 4 kat fazla yer tutar.

Bu yüzden **"bu model kaç GB ister" sorusunun tek bir cevabı yok.**
Cevap "bu model + şu parti boyutu kaç GB ister" şeklinde olur.

---

## Tahmini VRAM kullanımı

Resim boyutu 224×224, yarım hassasiyet (AMP) açık:

| Model | parti 16 | parti 32 | parti 64 |
|---|---|---|---|
| EfficientNet-B0 | ~1,5-2 GB | ~2-3 GB | ~4-5 GB |
| ViT-Small | ~1,5-2 GB | ~2-2,5 GB | ~3,5-4,5 GB |
| **ViT-Base** | ~3-4 GB | **~5-6 GB** | ~9-11 GB |
| Swin-Base | ~4-5 GB | ~7-9 GB | ~12-15 GB |
| Donmuş model (eğitim yok, sadece özet çıkarma) | — | ~1-1,5 GB | ~1,5-2 GB |

> ⚠️ Bunlar **kaba tahmin.** %30 kadar sapabilir. Gerçeğini ölçmek 3 satır (aşağıda).

Son satıra dikkat: modeli dondurduğunda gradyan ve optimizer tamponu hiç oluşmuyor.
Bellek neredeyse hiç kullanılmıyor. Yani 4 GB'lık bir kartta bile rahat koşar.

---

## Kart sınıfına göre ne yapabilirsin

| VRAM | Örnek kartlar | Durum |
|---|---|---|
| 4 GB | GTX 1650 | EfficientNet-B0 ve ViT-Small küçük partiyle olur. ViT-Base zorlama |
| 6 GB | RTX 2060, 3060 Laptop | ViT-Small rahat. ViT-Base parti 8-16 ile olur |
| 8 GB | RTX 3060 Ti, 4060 | ViT-Base parti 16-24. Çalışır |
| **12 GB** | **RTX 3060 12GB**, 4070 | ViT-Base parti 48-64 rahat. En iyi fiyat/fayda |
| 16 GB | 4070 Ti Super, 4080 | Sorun yok |
| 24 GB | 3090, 4090 | Her şey serbest |

İkinci önemli şey kartın nesli. **bf16** denen hassasiyet biçimi için RTX 30xx veya
üstü gerekiyor. Daha eski kartlarda fp16 kullanırsın; o da çalışır ama bazen sayısal
kararsızlık çıkarır.

**İki uyarı:**
- **AMD ekran kartı:** PyTorch'un AMD desteği Windows'ta pratikte sorunlu, Linux işi.
- **Mac (Apple Silicon):** çalışır ama yavaş, bazı işlemler desteklenmiyor.

En az uğraştıran yol NVIDIA + CUDA.

---

## VRAM yetmezse ne yaparsın

En etkiliden başlayarak:

**1. Parti boyutunu küçült, gradyan birikimi kullan.**
64 yerine 16 resimle çalış, 4 adımda bir güncelleme yap. Sonuç neredeyse aynı,
bellek dörde bölünür. En kolay çözüm, ilk bunu dene.

**2. Yarım hassasiyeti (AMP) aç.**
Sayıları 32 bit yerine 16 bit tut. Ara sonuçlar yarıya iner, üstelik hızlanır.
Zaten varsayılan olarak açık olsun.

**3. Gradyan kontrol noktası (gradient checkpointing).**
Ara sonuçları saklamak yerine gerektiğinde yeniden hesaplar. Bellekten %50-70
kazanırsın, hızdan ~%25 kaybedersin. `timm` kütüphanesinde tek satır:
`model.set_grad_checkpointing(True)`

**4. Modeli dondur.**
Donmuş model yolu. Bellek sorunu tamamen biter.

**5. Daha küçük model seç.**
ViT-Base yerine ViT-Small veya EfficientNet-B0.

---

## Listede olmayan yol: resmi küçültmek (BUNU YAPMA)

Bu projeye özgü bir tuzak, o yüzden ayrı başlık açıyorum.

Normalde "resmi 224 yerine 128 piksele indir, bellek düşsün" denir. **Bizim projede
bu her şeyi bozar.**

Neden: aradığımız iz **ince detaylarda** (yüksek frekanslarda) yaşıyor. Resmi
küçültmek tam olarak o ince detayları siliyor. Yani bellek kazanırsın ama
**ölçmeye çalıştığın sinyali yok edersin.** Sonra ölçtüğün şey üreticinin izi
olmaz, resmin içeriği olur.

**Doğrusu: küçültme değil, kırpma.**
Resmin kendi çözünürlüğünden 224×224'lük rastgele bir parça kes. İnce detaylar
korunur, bellek sabit kalır.

Bu alandaki çalışmaların standart yaklaşımı da bu. Proje raporunda gerekçesini
açıkça savunabileceğin bir tasarım kararı olur. (Ayrıntı:
`02-frekans-analizi-hipotez-ve-dayaniklilik.md`)

---

## Tahmine güvenme, ölç

Tek bir eğitim adımı koş ve gerçek rakamı gör:

```python
torch.cuda.reset_peak_memory_stats()

# ... bir eğitim adımı: ileri geçiş + geri yayılım + optimizer.step() ...

print(f"{torch.cuda.max_memory_allocated()/1e9:.2f} GB")
```

10 dakikalık iş. Saatlerce "CUDA out of memory" hatasıyla uğraşmaktan kurtarır.
Çıkan sayıya göre parti boyutunu seçersin.

---

## VRAM'den önce patlayacak şey: disk

Bunu sormuş olmadın ama ödünç bilgisayar soruyorsan bilmen gerekiyor,
çünkü darboğaz çoğu zaman ekran kartı değil:

- **Veri kümeleri büyük.** Bu alandaki kümeler on GB'lardan yüzlerce GB'a gidiyor.
  Kesin boyutları henüz doğrulamadık, ama **500 GB boş alan** istemek mantıklı.
  SSD olursa veri okuma çok daha hızlı olur.
- **Sistem RAM'i:** 16 GB alt sınır, 32 GB rahat.
- **Windows'ta bir tuzak:** PyTorch'un veri yükleyicisini birden fazla işçiyle
  (`num_workers > 0`) kullanacaksan kodun `if __name__ == "__main__":` koruması
  altında olması gerekir. Yoksa program kendini sonsuz kopyalar. Ciddi eğitim
  yapacaksan **WSL2** (Windows içinde Linux) belirgin şekilde daha rahat.

---

## Kendi bilgisayarında eğitmek mantıklı mı?

**Evet, hatta tercih edilir.** 12 GB sınıfı bir kart bu iş için Colab'ın verdiği
karttan belki 1,5-3 kat yavaş. Ama:

- **Saat sınırı yok.** Gece koşarsın, sabah bakarsın.
- **Oturum kopması yok.** Colab'ın en sinir bozucu tarafı bu.
- **Veri yerel diskte.** Buluttan yavaş okuma derdi yok.

Karar şöyle:

| Ödünç bilgisayarda | Ne yap |
|---|---|
| 12 GB veya üstü | Projenin tamamını orada koş, Colab'ı yedek tut |
| 8 GB | Yine orada koş, sadece parti boyutunu küçült, koşular uzar |
| 4-6 GB | Donmuş model ve küçük modelleri orada koş, ince ayarı Colab'a bırak |
| Ekran kartı yok / AMD / Mac | Colab'da eğit, analiz ve demoyu yerelde yap |

---

## Özet

- Önemli olan VRAM. 12 GB rahat, 8 GB yeter, 4 GB kısıtlı ama kullanılabilir.
- Belleği belirleyen şey model değil, **model + parti boyutu**.
- Yetmezse: parti boyutunu küçült, AMP aç, gradyan kontrol noktası kullan,
  modeli dondur.
- **Resmi küçültme — kırp.** Küçültmek bu projenin ölçtüğü sinyali yok ediyor.
- Tahmin etme, tek adım koşup ölç.
- Diski de sor: 500 GB boş alan + 16-32 GB RAM.
