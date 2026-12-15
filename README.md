# Akıllı Fabrika: Arıza Tespiti ve Makine Segmentasyonu Hackathonu

BIL 307 Hackathon projesi. Bu projede fabrika sensör verisinden makine arızaları tahmin ediliyor, makineler sensör profillerine göre kümeleniyor ve sensör verisinin yapısı PCA ile inceleniyor.

**Ana fikir:** Bir sensör değerinin normal olup olmadığı makine tipine bağlıdır. 7 mm/s titreşim bir makine için normalken başka bir makine için arıza belirtisi olabilir. Bu yüzden önce makine tipi sensörlerden (GMM ile) bulunuyor, ardından her ölçümün **kendi tipinin normalinden ne kadar saptığı** modele veriliyor. Yalnızca bu adım, CatBoost'un F1 skorunu **0.777'den 0.837'ye** çıkardı.

## Grup 8

| Ad Soyad | Öğrenci No |
|---|---|
| Enes Talha Şuekinci | 24010903051 |
| Berat Emiroğlu | 24010903045 |
| Batuhan Satılmış | 24010903039 |

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `notebook.ipynb` | Analizin tamamı: veri hazırlığı, sınıflandırma, kümeleme, PCA |
| `ozet.json` | Teslim özeti: yöntemler, denenen modeller, skorlar ve gerekçeler |
| `tahmin_ariza.csv` | Test verisi için arıza tahminleri (`id`, `ariza`) |
| `tahmin_kume.csv` | Kümeleme verisi için küme atamaları (`id`, `kume`) |

## Sonuçlar

### Görev 1: Veri hazırlığı
- **Hata kodları:** `-999` değerleri ve `nem_yuzde = 150` sensör hatası sayıldı ve eksik değere çevrildi. Diğer uç değerler arıza belirtisi olabileceği için korundu.
- **Eksik değerler:** Sayısal sütunların çoğunda yaklaşık %5 eksik var. Eksik °C değerleri `sicaklik_f` sütunundan dolduruldu. CatBoost ve LightGBM kalan eksikleri kendisi işliyor, diğer modellerde medyan kullanıldı.
- **Çıkarılan sütunlar:**
  - `teknisyen_cagrildi`: Arızayla neredeyse birebir örtüşüyor, çünkü teknisyen büyük olasılıkla arızadan sonra çağrılıyor. Bu bir veri sızıntısı olduğu için çıkarıldı.
  - `sicaklik_f`: `sicaklik_c` ile aynı bilgiyi taşıyor.
  - `id`, `seri_no`, `kalibrasyon_kodu`: Kimlik veya kod niteliğinde. `seri_no` yalnızca CV gruplaması için kullanıldı.
- **Ölçekleme ve kodlama:** Sensörler makine tipinin medyan ve standart sapmasına göre ölçeklendi. `vardiya` sütunu One-Hot Encoding ile kodlandı.

### Görev 2: Arıza tahmini
- **Doğrulama:** 3 tekrarlı, iç içe (nested) 5 katlı `StratifiedGroupKFold` kullanıldı (grup: `seri_no`).
- **Sınıf dengesizliği:** Arıza sınıfı verinin %12.7'si. Bunun için 0.5 yerine F1'i en yükselten karar eşiği seçildi: **0.374**. Bu eşik yalnızca eğitim katlarından seçildi.

| Model | Nested CV F1 |
|---|---|
| **CatBoost** (seçilen) | **0.837** |
| LightGBM | 0.830 |
| RandomForest | 0.822 |
| Karar Ağacı | 0.778 |
| SVM | 0.749 |
| Lojistik Regresyon | 0.732 |
| Naive Bayes | 0.721 |
| kNN | 0.692 |

**Seçilen modelin skorları:** CatBoost (`depth=2`, `iterations=400`) ile precision 0.851, recall 0.823, accuracy 0.959. F1 için %95 bootstrap güven aralığı 0.808–0.865. Daha derin ağaçlar CV skorunu artırmadan overfitting'i büyüttüğü için sığ model tercih edildi.

**En önemli 3 özellik** (SHAP ile doğrulandı): `titresim_mm_s`, `son_bakim_gun`, `sicaklik_c`.

**En zayıf nokta:** Titreşim veya bakım bilgisi eksik kayıtlarda F1 0.47'ye düşüyor. Bu iki ölçüm tam olduğunda F1 0.87.

### Görev 3: Makine segmentasyonu
- **Yöntem:** Gaussian Mixture Model (GMM) ile **K = 4** küme.
- **Neden K = 4:** Calinski-Harabasz, BIC ve Elbow yöntemleri K=4'ü gösterdi. Senaryodaki dört makine tipi de bu seçimi destekliyor.
- **Kullanılan sensörler:** Sıcaklık, titreşim, basınç (logaritması alınarak), akım ve gürültü kullanıldı. Devir ve nem bütün tiplerde benzer dağıldığı için çıkarıldı.
- **Tutarlılık:** K-Means, Ward ve GMM birbirine çok yakın sonuç verdi (ARI ≈ 0.98). Veri %80'lik alt örneklerle yeniden kümelendiğinde kümeler değişmedi (ARI = 1.00).

### Görev 4: PCA
7 sensör için ilk 4 bileşen varyansın **%95.5**'ini açıklıyor.
- **PC1 (%59.4):** Beş sensörün ortak yönü, yani makine tipi.
- **PC2 ve PC3:** Devir ve nemden geliyor. Varyans açıklıyorlar ama kümeleri ayırmıyorlar. Yüksek varyans her zaman yararlı bilgi anlamına gelmez.

## Çalıştırma

Notebook, `train.csv`, `test.csv`, `kumeleme.csv` ve `ozet.json` ile aynı klasörde baştan sona çalışır. Veri dosyaları bu repoda yer almıyor.

```bash
pip install numpy pandas matplotlib scikit-learn scipy catboost lightgbm
jupyter notebook notebook.ipynb
```

## Yapay zekâ kullanımı

Claude Code (Claude Opus 5.5) şu işlerde kullanıldı: veri analizi, yöntem ve özellik önerileri, model karşılaştırma deneyleri, istatistiksel testler, SHAP analizi, notebook kodunun ve `ozet.json` metinlerinin hazırlanması.
