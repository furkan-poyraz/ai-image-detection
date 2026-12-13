# 09 — Hangi metrik neyi ölçer: DeepShield değerlendirme rehberi

> **Ne anlatıyor:** Yapay zekâ üretimi görüntü tespitinde neden tek başına *Accuracy* raporlamanın yanlış olduğunu, literatürdeki standart değerlendirme metriklerinin (`AUROC`, `AP/PR-AUC`, `TPR@FPR`, `EER`, `Balanced Accuracy`, `Macro-F1`, `ECE`, `Brier`, `NLL`, `PPV`, `DeLong` testi ve `ONNX/INT8` hız metrikleri) neyi ölçtüğünü ve DeepShield tablolarında hangisinin nereye yazılacağını anlatır.
> **Tarih:** 2026-12-03

---

## Tek cümlede

DeepShield gibi çapraz-üretici ve gerçek dünya bozulması test eden bir projede tek bir `Accuracy` sayısı anlamlı değildir; **ayırt etme gücünü** (`AUROC`, `AP`), **düşük yanlış alarmda yakalamayı** (`TPR@FPR=%1`, `EER`), **olasılık güvenilirliğini** (`ECE`, `Brier`, taban oran `PPV`) ve **dağıtım maliyetini** (`Latency`, `RAM/VRAM`, `MB`) ayrı ayrı raporlamak zorundasın.

---

## Giriş: `Accuracy` neden tek başına çöker?

[1. belgede](01-nerede-cokuyor-caprazuretici-matris.md) ve [3. belgede](03-iddia-dili-ve-kalibrasyon.md) vurguladığımız gibi, standart sınıflandırma doğruluğu (`Accuracy = (TP + TN) / N`) yapay görüntü tespitinde iki ayrı tuzak yüzünden yanıltıcıdır:

1. **Sabit `0.5` eşik çöküşü (OOD kayması):** Bir dedektör tek bir üreticide (ör. ProGAN veya SD 1.5) eğitilip görmediği başka bir üreticiye (ör. difüzyon veya ticari bir model) uygulandığında, modelin ürettiği ham skorların dağılımı kayar. [UnivFD (Ojha vd., CVPR 2023)](https://arxiv.org/abs/2302.10174) çalışmasının gösterdiği gibi, geleneksel sınıflandırıcılar aşina olmadıkları yeni üretici çıktılarını çoğu zaman "gerçek" sınıfına atar; böylece sahte görüntülerin skorları `0.5` eşiğinin altına düşer. Bu durumda iki sınıf kısmen ayrılabiliyor olsa bile (sıralama hâlâ rastgeleden iyi olsa bile) `Accuracy@0.5` %50 bandına çökebilir. [Cozzolino vd. (CVPRW 2024)](https://arxiv.org/abs/2312.00195) da bu nedenle karar eşiğine bağımlı doğruluk yerine eşikten bağımsız sıralama metriklerini öne çıkarır.
2. **Sınıf dengesizliği tuzağı:** Gerçek dünyada incelenen bir görsel akışında sahtelerin oranı %1 veya %5 gibi düşük olabilir. Test kümesinde %99 gerçek, %1 sahte varsa her şeye "gerçek" diyen hiçbir işe yaramaz bir model %99 `Accuracy` alır ([belge 1 §6](01-nerede-cokuyor-caprazuretici-matris.md#6-hangi-sayıyı-rapor-edeceksin-bu-kısmı-çoğu-proje-yanlış-yapıyor)).

Bu iki tuzak yüzünden DeepShield değerlendirme hattı metrikleri **beş katmana** ayırır.

---

## 1. Ayırt Etme (Eşikten Bağımsız) Metrikleri

Bu metrikler `0.5` gibi keyfi bir karar eşiği seçmeden, modelin sahte ve gerçek görüntüleri **skor sıralamasında ne kadar iyi ayırdığını** ölçer.

### `AUROC` (ROC-AUC)

- **Tam tanım:** ROC eğrisi (yanlış pozitif oranı `FPR` eksenine karşı doğru pozitif oranı `TPR`) altında kalan alandır. Olasılıksal anlamı şudur: *rastgele seçilen bir sahte görüntünün modelden aldığı skorun, rastgele seçilen bir gerçek görüntünün skorundan büyük olma olasılığı.*
- **Yorumu:** `0.50` = yazı tura (hiç ayırt edemiyor), `1.00` = kusursuz ayrım. `0.50`'nin altı modelin işaretinin ters döndüğünü gösterir.
- **Ne zaman kullanılır:** [DeepfakeBench (Yan vd., NeurIPS 2023)](https://arxiv.org/abs/2307.01426), [GenImage (Zhu vd., NeurIPS 2023)](https://arxiv.org/abs/2306.08571), [Cozzolino vd. (CVPRW 2024)](https://arxiv.org/abs/2312.00195) ve [AI-GenBench (Pellegrini vd., 2025)](https://arxiv.org/abs/2504.20865) ölçütlerinde temel sıralama metriğidir. DeepShield'da **N×N çapraz-üretici matrisinin** ve **bozulma (JPEG/yeniden boyutlandırma) matrisinin** ana hücre değeri `AUROC` olmalıdır.

### `AP` / `PR-AUC` (Average Precision)

- **Tam tanım:** Precision-Recall (Kesinlik–Duyarlılık) eğrisinin özetidir; farklı karar eşiklerinde elde edilen kesinlik (`Precision = TP / (TP + FP)`) değerlerinin, her adımdaki duyarlılık (`Recall = TPR`) artışıyla ağırlıklandırılmış ortalamasıdır.
- **Neden AUROC'u tamamlar:** [Saito ve Rehmsmeier (PLOS ONE, 2015)](https://doi.org/10.1371/journal.pone.0118432) tarafından gösterildiği üzere, sınıflar dengesiz olduğunda (gerçek görüntüler sahtelerden çok daha fazla olduğunda) `FPR = FP / (FP + TN)` paydasındaki çok büyük `TN` nedeniyle ROC eğrisi iyimser görünebilir. `Precision` doğrudan yanlış alarmları (`FP`) doğru yakalamalarla (`TP`) kıyasladığı için **sahte oranının düşük olduğu değerlendirmelerde** modelin yanlış alarm baskısını gizlemez.
- **Literatürdeki yeri:** [UnivFD (Ojha vd., CVPR 2023)](https://arxiv.org/abs/2302.10174) her üretici için `AP` ve üreticiler ortalaması olarak `mAP` raporlar; [DeepfakeBench](https://arxiv.org/abs/2307.01426) da standart çıktılarına `AP`'yi dahil eder. Dengesiz test alt-kümelerinde `AUROC` ile birlikte mutlaka verilmelidir.

---

## 2. Operasyonel Eşik ve Denge Metrikleri

Sıralama iyi olsa bile gerçek bir arayüzde kullanıcıya bir eşik üzerinden uyarı verilir. Bu katman, belirli bir çalışma noktasındaki gerçek maliyeti ölçer.

### `TPR@FPR=%1` ve `TPR@FPR=%5`

- **Tanım:** Yanlış alarm oranını (`FPR`) sabit ve çok düşük bir tavanın (ör. %1 veya %5) altında tutacak karar eşiği seçildiğinde, gerçekte sahte olan görüntülerin yüzde kaçının yakalanabildiğidir (`TPR`).
- **Neden operasyonel altın standarttır:** [3. belgedeki](03-iddia-dili-ve-kalibrasyon.md#3-asıl-yıkıcı-mesele-taban-oran-base-rate) taban oran hesabı bunun nedenini açıkça gösterir: sahtelerin yalnızca %1 olduğu bir havuzda `FPR = %5` demek, yanlış alarmların doğru alarmları katbekat bastırması demektir. Gerçek kullanımda sistem yöneticisinin seçeceği bütçe "kaç masum fotoğrafa yanlışlıkla sahte diyebilirim?" (`FPR`) sınırıdır.
- **Uygulama kuralı:** Eşik değeri test verisine bakılarak değil, **doğrulama (validation) kümesindeki gerçek görüntüler** üzerinden `FPR <= 0.01` (veya `0.05`) olacak şekilde sabitlenmeli; ardından test kümesinde elde edilen `TPR` ve gerçekleşen `FPR` raporlanmalıdır.

### `EER` (Equal Error Rate — Eşit Hata Oranı)

- **Tanım:** Yanlış kabul oranı (`FAR` / `FPR`) ile yanlış ret oranı (`FRR` / `FNR = 1 - TPR`) değerlerinin birbirine eşitlendiği çalışma noktasındaki hata oranıdır.
- **Yorumu:** Küçük olması iyidir (`0.00` kusursuz, `0.50` rastgele).
- **Literatürdeki yeri:** [DeepfakeBench (Yan vd., NeurIPS 2023)](https://arxiv.org/abs/2307.01426) tarafından tüm dedektörler için standart olarak hesaplanan temel hata metriklerinden biridir. Tek bir özet eşik noktası üzerinden modelleri kıyaslamak için kullanılır.

### `Balanced Accuracy` ve `Macro-F1` (ve OOD eşik uyarısı)

- **`Balanced Accuracy`:** İki sınıfın duyarlılıklarının aritmetik ortalamasıdır: `(TPR + TNR) / 2`. Sınıf dengesizliği olsa bile çoğunluk sınıfının skoru ezmesini engeller; %50'ye düşen dengesiz bir tahminde gerçek durumu gösterir.
- **`Macro-F1`:** Gerçek ve sahte sınıfları için hesaplanan F1 skorlarının ağırlıksız ortalamasıdır: `(F1_gercek + F1_sahte) / 2`. Model iki sınıftan birine çökerse sert biçimde düşer.

> **Kritik OOD uyarısı (eşik-kalibrasyon tuzağı):** `Balanced Accuracy` ve `Macro-F1` **eşiğin konumuna bağımlıdır**. IID doğrulama kümesinde `0.5` eşiğiyle iyi çalışan bir model, görülmemiş bir OOD üreticiye veya JPEG sıkıştırmasına maruz kaldığında logit/olasılık dağılımı kaydığı için `Balanced Accuracy@0.5` çökebilir — üstelik sınıflar kısmen ayrılabilir durumdayken bile. Bu yüzden:
> 1. `Balanced Accuracy` ve `Macro-F1`'i asla `AUROC`/`AP` olmadan tek başına sunma.
> 2. Hangi eşikle hesaplandığını (`@0.5` mı, `@val-FPR=%1` mi) tabloda açıkça yaz; **asla OOD test kümesine bakarak eşik ayarlama.**

---

## 3. Kalibrasyon ve Güvenilirlik Metrikleri

[3. belgede](03-iddia-dili-ve-kalibrasyon.md#2-kalibrasyon-nedir-nasıl-ölçülür-nasıl-düzeltilir) açıklandığı gibi, arayüzde kullanıcıya `0.96` gibi bir skor göstermek, o skorun **gerçek bir olasılık** gibi davranmasını gerektirir. [Guo vd. (ICML 2017)](https://arxiv.org/abs/1706.04599), modern derin sinir ağlarının sistematik olarak **aşırı özgüvenli (overconfident)** olduğunu ve bunun şu metriklerle ölçülmesi gerektiğini göstermiştir:

### Güvenilirlik Diyagramı (Reliability Diagram) ve `ECE`

- **Güvenilirlik diyagramı:** Tahmin edilen olasılıkları $M$ eşit aralığa (ör. 10 kova: `[0.0–0.1], ..., (0.9–1.0]`) böler; her kovadaki ortalama tahmin skorunu (x ekseni), o kovadaki gerçek sahte oranına (y ekseni) karşı çizer. Kusursuz kalibre bir model $y = x$ köşegeni üzerinde durur.
- **`ECE` (Expected Calibration Error):** Kovalardaki sapmaların, kova örnek sayısıyla ağırlıklandırılmış mutlak ortalamasıdır ([Guo vd., 2017](https://arxiv.org/abs/1706.04599)):

$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$

Düşük `ECE` daha iyi kalibrasyon anlamına gelir (`0.00` ideal). *(Not: İkili tespit arayüzünde `P(sahte)` için `[0.0, 1.0]` kovaları üzerinden hesaplanan pozitif-sınıf ECE, `sklearn.calibration.calibration_curve` diyagramıyla birebir örtüşür; çok sınıflı veya tahmin edilen sınıf güveni için `max(p, 1-p)` kullanılır.)*

### `Brier Score` ve `NLL` (Negative Log-Likelihood)

- **`Brier Score`:** Tahmin edilen olasılık ile gerçek etiket (`0` veya `1`) arasındaki karesel hatanın ortalamasıdır: $\text{BS} = \frac{1}{N}\sum_{i=1}^N (p_i - y_i)^2$. Hem kalibrasyonu hem ayırt etme gücünü aynı anda ölçen uygun bir puanlama kuralıdır (*proper scoring rule*); `0.00` idealdir, her örneğe `0.5` diyen dengeli tahmin `0.25` alır.
- **`NLL` (Log Loss / Binary Cross-Entropy):** $-\frac{1}{N}\sum_{i=1}^N [y_i \log p_i + (1-y_i)\log(1-p_i)]$. Yanlış olduğu hâlde çok yüksek özgüven (`0.99` gibi) veren tahminleri çok sert cezalandırır.
- **Sıcaklık ölçeklendirme (Temperature Scaling) bağlantısı:** [Guo vd. (2017)](https://arxiv.org/abs/1706.04599), doğrulama kümesinde `NLL`'yi minimize eden tek bir skaler sıcaklık parametresi $T$ ile logitleri bölmenin ($\sigma(z/T)$), modelin sıralamasını (`AUROC`, `AP`) hiç bozmadan `ECE` ve `NLL`'yi dramatik biçimde düşürdüğünü göstermiştir. Ancak [3. belgede](03-iddia-dili-ve-kalibrasyon.md#2-kalibrasyon-nedir-nasıl-ölçülür-nasıl-düzeltilir) vurgulandığı üzere: **IID doğrulamada öğrenilen $T$, OOD üreticiye geçildiğinde kalibrasyonu korumaz.** DeepShield'da `ECE`, `Brier` ve `NLL`'yi hem IID hem OOD üzerinde ölçmek projenin temel bulgularından biridir.

### Taban Oran Kesinliği (`PPV` — Positive Predictive Value)

Test kümen %50 sahte / %50 gerçek dengeli olsa bile, gerçek dünyada sahte görsel oranı ($\pi$) çok daha düşüktür. Bayes teoremiyle belirli bir $\pi$ taban oranında alarm kesinliği şöyle hesaplanır:

$$\text{PPV}(\pi) = \frac{\text{TPR} \cdot \pi}{\text{TPR} \cdot \pi + \text{FPR} \cdot (1 - \pi)}$$

[3. belgedeki](03-iddia-dili-ve-kalibrasyon.md#3-asıl-yıkıcı-mesele-taban-oran-base-rate) senaryo üzerinden örnek (`TPR = %95` varsayımıyla aritmetik örnek):

| `FPR` düzeyi | `PPV` ($\pi = \%1$ sahte) | `PPV` ($\pi = \%5$ sahte) | Yorum |
|---|---|---|---|
| `%5,0` | **%16,1** | **%50,0** | %1 sahte havuzunda alarmların 5'te 4'ü yanlış |
| `%1,0` | **%49,0** | **%83,3** | Ön tarama eşiği; insan incelemesi şart |
| `%0,5` | **%65,7** | **%90,9** | Yüksek kaliteli ön eleme |
| `%0,1` | **%90,6** | **%98,0** | Çok düşük yanlış alarm bütçesi (`TPR` bedeli ölçülür) |

Bu tablo, neden `Accuracy` değil **`TPR@FPR=%1` ve `PPV@%1 / %5`** raporladığımızı tek bakışta kanıtlar.

---

## 4. İstatistiksel Raporlama Metrikleri

### Çoklu tohum (`mean ± std`) ve istatistiksel anlamlılık (`DeLong` testi)

- **3 tohum (seed) ile `ortalama ± standart sapma`:** [1. belgede](01-nerede-cokuyor-caprazuretici-matris.md#6-hangi-sayıyı-rapor-edeceksin-bu-kısmı-çoğu-proje-yanlış-yapıyor) belirtildiği gibi, tek bir eğitim koşusu rastgele ağırlık ilklendirme ve veri karıştırma gürültüsü taşır. Her ana deneyi en az **3 farklı tohum** ile tekrarlayıp `mean ± std` yaz.
- **DeLong testi (iki ROC-AUC karşılaştırması):** Aynı test kümesi üzerinde eğitilmiş/çalıştırılmış iki modelin (ör. *temel model* ile *veri artırmalı model* ya da *FP32* ile *INT8*) `AUROC` değerleri arasındaki farkın şansa bağlı olup olmadığını test etmek için [DeLong, DeLong ve Clarke-Pearson (Biometrics, 1988)](https://pubmed.ncbi.nlm.nih.gov/3203132/) tarafından önerilen parametrik olmayan **DeLong testi** (p-değeri ve %95 güven aralığı) kullanılır. `AP` ve `TPR@FPR=%1` içinse 1000–2000 tekrarlı katmanlı *bootstrap* %95 güven aralığı hesaplanır.

---

## 5. Hız ve Verimlilik Metrikleri (Nisan / ONNX & INT8 aşaması)

Modeli ONNX formatına aktarıp INT8 nicemleme (quantization) uyguladığında hız kazanımının doğruluk/kalibrasyon bedelini gizlememek için şu üç verimlilik metriği, kalite farkıyla birlikte raporlanır:

1. **Gecikme (`Latency`, ms/görüntü):** Isınma (*warmup*) turlarından sonra tek görüntü (`batch_size = 1`) çıkarım süresinin **medyan** ve **p95** değeri (mutlaka donanımı — ör. CPU modeli / GPU adı — ve çalışma zamanını belirterek).
2. **Tepe Bellek (`Peak RAM / VRAM`, MB):** Çıkarım sırasında sürecin ulaştığı en yüksek sistem belleği (RSS) ve varsa ekran kartı belleği.
3. **Model Boyutu (`Model Size`, MB):** Disk üzerindeki ağırlık dosyası boyutu (`PyTorch FP32` → `ONNX FP32` → `ONNX INT8`).
4. **Kalite–verimlilik takası:** Her satırda mutlaka `ΔAUROC`, `ΔTPR@FPR=%1` ve `ΔECE` farkları da yer almalıdır ("2,4× hızlandı ama `TPR@FPR=%1` 3 puan düştü" diyebilmek için).

---

## Özet Karar Tablosu (DeepShield'da Hangi Tabloya Hangi Metrik Yazılacak?)

| Değerlendirme / Rapor Tablosu | Birincil Metrik(ler) | İkincil / Destekleyici Metrik(ler) | Kaçınılacak Hata |
|---|---|---|---|
| **N×N Çapraz-Üretici Matrisi** | `AUROC` (3 tohum `mean ± std`) | `AP / mAP`, `TPR@FPR=%1` | Sabit `@0.5 Accuracy` ile OOD matrisi doldurmak |
| **Bozulma (JPEG / Resize / Bulanıklık) Eğrisi** | `AUROC`, `TPR@FPR=%1` | `EER`, `AP` | Sadece sıkıştırılmamış ham testte rapor vermek |
| **Eşik & Operasyonel Maliyet Analizi** | `TPR@FPR=%1`, `TPR@FPR=%5`, `PPV(%1 / %5)` | `EER`, `Balanced Acc`, `Macro-F1` | Eşiği OOD test kümesine bakarak seçmek |
| **Kalibrasyon & Güvenilirlik Analizi** | `ECE`, `Brier Score`, `NLL` | Güvenilirlik diyagramı, sıcaklık $T$ | IID kalibrasyonun OOD'de de geçerli olduğunu varsaymak |
| **İyileştirme / Ablasyon Karşılaştırması** | `ΔAUROC` + **DeLong p-değeri** | 3 tohum `mean ± std`, bootstrap %95 GA | Gürültü içindeki %1–2 farkı kesin kazanım sunmak |
| **Dağıtım / ONNX & INT8 Tablosu** | `Latency (ms, medyan/p95)`, `Model MB` | `Peak RAM/VRAM (MB)`, `ΔAUROC`, `ΔECE` | Kalite ve kalibrasyon kaybını gizleyip sadece hız yazmak |

---

## Minimal Çalışan Python / `scikit-learn` Değerlendirme Kodu

Aşağıdaki betik, elindeki gerçek etiketler (`y_true`: `0 = gerçek`, `1 = sahte`) ve model olasılıkları (`y_prob`: `P(sahte)`) üzerinden tüm temel metrikleri tek seferde hesaplar:

```python
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)


def compute_eer(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """FPR ve FNR (1 - TPR) oranlarının eşitlendiği EER noktasını hesaplar."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    thr = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else 1.0
    return eer, thr


def tpr_at_fpr(
    y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float = 0.01
) -> tuple[float, float]:
    """FPR <= target_fpr koşulunu sağlayan en yüksek TPR ve eşiğini döndürür."""
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    valid = fpr <= target_fpr
    if not np.any(valid):
        return 0.0, 1.0
    idx = int(np.where(valid)[0][-1])
    thr = float(thresholds[idx]) if np.isfinite(thresholds[idx]) else 1.0
    return float(tpr[idx]), thr


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """P(sahte) için [0, 1] aralığında M kovalı Expected Calibration Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi) if i == 0 else (y_prob > lo) & (y_prob <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(y_true[mask]))
            bin_conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_ppv(tpr: float, fpr: float, prevalence: float) -> float:
    """Verilen taban oranda (prevalence) beklenen alarm kesinliğini (PPV) hesaplar."""
    tp_rate = tpr * prevalence
    fp_rate = fpr * (1.0 - prevalence)
    denom = tp_rate + fp_rate
    return float(tp_rate / denom) if denom > 0.0 else 0.0


def evaluate_detector(
    y_true: np.ndarray, y_prob: np.ndarray, fixed_threshold: float = 0.5
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= fixed_threshold).astype(int)

    eer, eer_thr = compute_eer(y_true, y_prob)
    tpr_1, thr_1 = tpr_at_fpr(y_true, y_prob, target_fpr=0.01)
    tpr_5, _ = tpr_at_fpr(y_true, y_prob, target_fpr=0.05)

    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "ap": float(average_precision_score(y_true, y_prob)),
        "eer": eer,
        "eer_threshold": eer_thr,
        "tpr_at_fpr_1pct": tpr_1,
        "thr_at_fpr_1pct": thr_1,
        "tpr_at_fpr_5pct": tpr_5,
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "ece_10bin": compute_ece(y_true, y_prob, n_bins=10),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "nll": float(log_loss(y_true, np.clip(y_prob, 1e-7, 1.0 - 1e-7), labels=[0, 1])),
        "ppv_at_1pct_prev_fpr1": compute_ppv(tpr_1, 0.01, prevalence=0.01),
        "ppv_at_5pct_prev_fpr1": compute_ppv(tpr_1, 0.01, prevalence=0.05),
    }


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    y_true_demo = np.array([0] * 500 + [1] * 500)
    y_prob_demo = np.clip(
        np.concatenate([rng.beta(2, 6, 500), rng.beta(5, 2, 500)]), 0.0, 1.0
    )
    for k, v in evaluate_detector(y_true_demo, y_prob_demo).items():
        print(f"{k:24s}: {v:.4f}")
```

---

## Doğrulanmış Kaynaklar

1. **DeepfakeBench:** Yan, Z., Zhang, Y., Yuan, X., Lyu, S., & Wu, B. (2023). *DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection*. NeurIPS 2023 (Datasets and Benchmarks Track). [arXiv:2307.01426](https://arxiv.org/abs/2307.01426) · [GitHub](https://github.com/SCLBD/DeepfakeBench)
2. **UnivFD:** Ojha, U., Li, Y., & Lee, Y. J. (2023). *Towards Universal Fake Image Detectors that Generalize Across Generative Models*. CVPR 2023. [arXiv:2302.10174](https://arxiv.org/abs/2302.10174)
3. **CLIP ile Genelleme ve Dayanıklılık:** Cozzolino, D., Poggi, G., Corvi, R., Nießner, M., & Verdoliva, L. (2024). *Raising the Bar of AI-generated Image Detection with CLIP*. CVPR Workshops 2024. [arXiv:2312.00195](https://arxiv.org/abs/2312.00195)
4. **GenImage:** Zhu, M., Chen, H., Yan, Q., Huang, X., Lin, G., Li, W., Tu, Z., Hu, H., Hu, J., & Wang, Y. (2023). *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*. NeurIPS 2023. [arXiv:2306.08571](https://arxiv.org/abs/2306.08571)
5. **AI-GenBench:** Pellegrini, L., Cozzolino, D., Pandolfini, S., Maltoni, D., Ferrara, M., Verdoliva, L., Prati, M., & Ramilli, M. (2025). *AI-GenBench: A New Ongoing Benchmark for AI-Generated Image Detection*. arXiv 2025 / IJCNN 2025 Verimedia Workshop. [arXiv:2504.20865](https://arxiv.org/abs/2504.20865)
6. **Kalibrasyon ve Temperature Scaling:** Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
7. **Sınıf Dengesizliğinde PR-AUC ve ROC-AUC:** Saito, T., & Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets*. PLOS ONE. [DOI: 10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432)
8. **DeLong Testi (İlişkili ROC-AUC Karşılaştırması):** DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). *Comparing the Areas under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach*. Biometrics, 44(3), 837–845. [PubMed 3203132](https://pubmed.ncbi.nlm.nih.gov/3203132/) · [DOI: 10.2307/2531595](https://doi.org/10.2307/2531595)
9. **scikit-learn Metrik ve Kalibrasyon Belgeleri:** [`roc_auc_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) · [`average_precision_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) · [`balanced_accuracy_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html) · [`brier_score_loss`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html) · [`calibration_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html)
