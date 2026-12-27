# Eşik (Threshold) Ayarlama Aracı

## Problem
Sınıflandırma modelinde `predict_proba` eşiği 0.1–0.9 arasında değiştirilerek precision/recall hesaplanır ve iki senaryo için eşik seçilir.

## Veri kaynağı
- Hastalık taraması: [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), scikit-learn içinden yüklenir.
- Spam filtresi: [make_classification](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_classification.html) ile üretilen yapay veri.

## Çalıştırma
```
pip install -r requirements.txt
python esik_araci.py
python esik_araci.py --esik 0.35
```

## Akış şeması
![Akış şeması](akis_semasi.png)

## Sonuçlar
| Senaryo | Eşik | Test precision | Test recall |
|---|---|---|---|
| Hastalık taraması | 0.3 | 0.976 | 0.952 |
| Spam filtresi | 0.6 | 0.950 | 0.650 |

![PR grafiği](outputs/pr_grafigi.png)

## Sınırlılıklar
1. Spam verisi yapaydır.
2. Hastalık veri seti küçüktür.
3. Tek veri bölmesi kullanıldı, çapraz doğrulama yok.
4. Yalnızca lojistik regresyon denendi.
