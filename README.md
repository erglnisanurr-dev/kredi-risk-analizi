# Karar Ağacı ile Kredi Riski Sınıflandırması

## Proje Amacı
Başvuru bilgilerine göre bir müşterinin kredi durumunun iyi (`good`) mi kötü (`bad`) mü olacağını Decision Tree Classification ile tahmin etmek.

## Veri Kaynağı
`credit_data`: R `modeldata` paketindeki kredi skorlama verisi, [Rdatasets](https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/modeldata/credit_data.csv) üzerinden indirildi (yalnızca satır numarası sütunu çıkarıldı).
4454 satır, 13 özellik, 1 hedef (`Status`: 3200 good, 1254 bad). Eksik değerler: Income, Assets, Debt, Home, Job, Marital.

## Yöntem
1. EDA: özet istatistikler, hedef dağılımı, histogramlar, korelasyon ısı haritası.
2. %80 eğitim / %20 test (stratified).
3. Pipeline: eksik değer doldurma, One-Hot Encoding, StandardScaler (sızıntıyı önlemek için yalnızca eğitim verisinden öğrenilir).
4. GridSearchCV (5 katlı, F1) ile `entropy`, `max_depth=6`, `min_samples_leaf=20`, `class_weight="balanced"` seçildi.

## Sonuçlar (test seti)
| Model | Eğitim Acc. | Test Acc. | F1 (bad) | ROC-AUC |
|---|---|---|---|---|
| Referans (hep good) | 0.718 | 0.718 | 0.000 | 0.500 |
| Sınırsız ağaç | 1.000 | 0.718 | 0.509 | 0.657 |
| Ayarlanmış ağaç | 0.744 | 0.694 | 0.584 | 0.783 |

## Yorum
- Sınırsız ağaç eğitim verisini ezberliyor (aşırı öğrenme); parametre sınırlaması bunu büyük ölçüde gideriyor.
- Ayarlanmış modelin accuracy değeri referansın biraz altında; çünkü sınıf ağırlığı ile kötü kredileri yakalamaya öncelik veriliyor (recall 0.76).
- Precision 0.47: "kötü" denilen başvuruların yarısından fazlası aslında iyi. Model tek başına ret kararı için kullanılmamalı.

## Çalıştırma
```bash
pip install -r requirements.txt
jupyter notebook karar_agaci.ipynb
```

## Web sayfası
Sonuçları görmek için `index.html` dosyasını tarayıcıda açın (`style.css` ve `images/` aynı klasörde olmalı).

## Veri Dosyaları
- `credit_data.csv`: ham veri
- `data/eksik_degerli_satirlar.csv`: en az bir eksik değeri olan satırlar
- `data/eksik_deger_ozeti.csv`: sütun bazında eksik sayısı
- `data/egitim_islenmis.csv`, `data/test_islenmis.csv`: doldurulmuş, kodlanmış, ölçeklenmiş veri (`bad`: 1 = kötü)

Bu dosyalar `python veri_hazirla.py` komutuyla yeniden üretilir.
