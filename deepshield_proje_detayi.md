# DeepShield: Proje Detay Kılavuzu & Çalışma Mekanizması

Bu belge, **"DeepShield: GenAI / Diffusion Görsel Deepfake Tespit Platformu (Explainable AI)"** projesinin ne anlama geldiğini, neyi ölçtüğünü ve adım adım ne yapıldığını açıklamaktadır.

---

## 1. Başlığın Kelime Kelime Anlamı

| Kavram | Anlamı ve Projedeki Yeri |
|---|---|
| **GenAI / Diffusion** | Midjourney, Stable Diffusion, Flux gibi piksel üreten modern üretken yapay zeka modelleri. |
| **Adli Bilişim Platformu (Digital Forensics)** | Mahkemelerde, siber güvenlikte veya haber doğrulama merkezlerinde bir görselin yapay zeka üretimi olup olmadığını analiz eden yazılım. |
| **Çoklu Analiz (Spatial + Frekans)** | Karar verirken sadece tek bir veriye değil; hem piksel dokusuna hem de sinyal/frekans özelliklerine aynı anda bakılması. |
| **Explainable AI (XAI)** | Yapay zekanın kapalı bir kutu ("kara kutu") olmaktan çıkarılıp, kararını neden aldığını görsel ısı haritalarıyla (Grad-CAM) açıklaması. |

---

## 2. Neyi Ölçüyoruz? (Matematiksel ve Algoritmik Olarak)

İnsan gözü iyi yapılmış bir Midjourney veya difüzyon görseline baktığında sahte olduğunu anlayamaz. Ancak algoritmik olarak geride kalan **3 somut iz** ölçülür:

### 1. Frekans Domeni Anomalileri (FFT - Fourier Analizi)
* **Mantık:** Doğal bir kamera sensörü (CMOS/CCD) ışığı yakalarken doğal bir lens paraziti bırakır. Üretken modeller (Diffusion/GAN) ise görüntüyü gürültüden (noise) adım adım türetirken yüksek frekanslarda insan gözünün göremediği matematiksel ızgara desenleri (grid artifacts) bırakır.
* **Ne Ölçülür:** Görüntüye 2D Fast Fourier Transform (FFT) uygulanarak güç spektrumu (Power Spectrum) çıkarılır. Sahte görsellerde bu spektrumda normal fotoğraflarda olmayan radyal sapmalar ölçülür.

### 2. Görsel ve Fiziksel Tutarsızlıklar (Uzamsal / Spatial)
* **Görsellerde:** Saç telleri sınırları, kulak memesi simetrisi, doku sürekliliği ve arka plan perspektifindeki mikroskobik bozulmalar ölçülür.

### 3. Yapay Zeka Parmak İzi Skoru (Deepfake Confidence Score)
* Sisteme verilen medya için %0 ile %100 arasında bir sahtelik olasılık skoru hesaplanır (Örn: *%96.4 Sahte - Stable Diffusion XL ile üretilmiş olma olasılığı yüksek*).

---

## 3. Çalışmada Adım Adım Ne Yapıyoruz?

Sistem 4 ana yazılım bloğundan oluşur:

```
[Kullanıcı Arayüzü: Şüpheli Görsel Yüklenir]
                       │
         ┌─────────────┴─────────────┐
         ▼                           ▼
[Modül 1: Frekans Analizi]    [Modül 2: Derin Öğrenme Modeli]
OpenCV FFT ile frekans         Swin Transformer ile piksel
desenleri çıkarılır.           düzeyinde doku analizi yapılır.
         │                           │
         └─────────────┬─────────────┘
                       ▼
         [Modül 3: Karar & XAI Motoru]
         1. Sahtelik Olasılığı (%97.2)
         2. Grad-CAM Isı Haritası (Kırmızı alanlar: sahte bölgeler)
                       ▼
         [Modül 4: Adli Rapor Üretimi (PDF)]
         Hangi piksellerin sahte olduğunu gösteren PDF raporu.
```

1. **Veri Toplama ve Hazırlık (Sıfır Maliyet):**
   - HuggingFace ve açık kaynak depolar üzerindeki AI-üretilmiş görsel / Diffusion tespiti veri setleri indirilir.
2. **Algoritma Geliştirme (Python / PyTorch):**
   - Fotoğrafın FFT frekans haritasını çıkaran OpenCV fonksiyonu yazılır.
   - Görüntü sınıflandırıcı (Swin Transformer veya EfficientNet) eğitilir/fine-tune edilir.
3. **Açıklanabilirlik Katmanı (Explainability):**
   - Grad-CAM algoritması entegre edilir. Model görseldeki sahte bölgeyi kırmızı çerçeve/ısı haritasıyla işaretler.
4. **Kullanıcı Paneli & Raporlama (Web Arayüzü):**
   - Streamlit veya React ile sade bir arayüz yapılır. Kullanıcı görseli sürükleyip bırakır, analizi izler ve *"Teknik İnceleme Raporunu İndir (PDF)"* butonuna basar.
