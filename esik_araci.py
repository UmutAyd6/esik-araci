"""Eşik (threshold) ayarlama aracı.
Kullanım:
  python esik_araci.py                  # tablolar + grafik + etkileşimli mod
  python esik_araci.py --esik 0.35      # tek bir eşiği dene
Gerekenler: pip install scikit-learn pandas matplotlib
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CIKTI = Path(__file__).resolve().parent / "outputs"
ESIKLER = np.round(np.arange(0.1, 0.91, 0.1), 1)


def hazirla(X, y):
    """%60 eğitim, %20 doğrulama (eşik seçimi), %20 test (son rapor)."""
    X_tr, X_kal, y_tr, y_kal = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
    X_val, X_te, y_val, y_te = train_test_split(X_kal, y_kal, test_size=0.5, stratify=y_kal, random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(X_tr, y_tr)
    return (y_val, model.predict_proba(X_val)[:, 1]), (y_te, model.predict_proba(X_te)[:, 1])


def senaryolar():
    veri = load_breast_cancer()
    # sklearn'de 0 = kötü huylu; hastalığı pozitif sınıf (1) yapıyoruz
    hastalik = hazirla(veri.data, (veri.target == 0).astype(int))
    # Spam: yapay veri, yaklaşık %20 spam
    X, y = make_classification(n_samples=5000, n_features=20, n_informative=8, weights=[0.8],
                               class_sep=1.5, random_state=42)
    spam = hazirla(X, y)
    # (ad, veri, korunacak metrik, hedef, en iyilenecek metrik, gerekçe)
    return [
        ("Hastalık taraması", hastalik, "recall", 0.95, "precision",
         "Hastayı kaçırmak (FN), gereksiz ek testten (FP) çok daha pahalı."),
        ("Spam filtresi", spam, "precision", 0.95, "recall",
         "Önemli bir maili spam'e atmak (FP), bir spam'i kaçırmaktan (FN) daha kötü."),
    ]


def metrikler(y, p, esik):
    tahmin = (p >= esik).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, tahmin, labels=[0, 1]).ravel()
    return {"esik": esik,
            "precision": precision_score(y, tahmin, zero_division=0),
            "recall": recall_score(y, tahmin, zero_division=0),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def tablo(y, p):
    return pd.DataFrame([metrikler(y, p, e) for e in ESIKLER])


def esik_sec(t, korunan, hedef, diger):
    """Hedefi sağlayan eşikler içinde diğer metriği en yüksek olanı seçer."""
    uygun = t[t[korunan] >= hedef]
    if uygun.empty:  # hedef tutmuyorsa korunan metriği en yüksek olan
        return t.loc[t[korunan].idxmax(), "esik"], False
    return uygun.sort_values([diger, korunan], ascending=False).iloc[0]["esik"], True


def rapor():
    CIKTI.mkdir(exist_ok=True)
    fig, eksenler = plt.subplots(1, 2, figsize=(13, 5))
    kararlar, modeller = [], []
    for ax, (ad, (val, test), korunan, hedef, diger, neden) in zip(eksenler, senaryolar()):
        t_val = tablo(*val)
        esik, tuttu = esik_sec(t_val, korunan, hedef, diger)
        v, s = metrikler(*val, esik), metrikler(*test, esik)
        print(f"\n=== {ad}: doğrulama seti ===")
        print(t_val.to_string(index=False, float_format="%.3f"))
        t_val.to_csv(CIKTI / f"tablo_{'hastalik' if korunan == 'recall' else 'spam'}.csv", index=False)
        kararlar.append({"senaryo": ad, "kural": f"{korunan} >= {hedef}" + ("" if tuttu else " (tutmadı)"),
                         "esik": esik, "val_P": v["precision"], "val_R": v["recall"],
                         "test_P": s["precision"], "test_R": s["recall"], "gerekce": neden})
        modeller.append((ad, test))

        prec, rec, _ = precision_recall_curve(*val)
        ax.plot(rec, prec, label="PR eğrisi")
        ax.scatter(t_val["recall"], t_val["precision"], s=25, color="gray", label="eşikler 0.1–0.9")
        ax.scatter(v["recall"], v["precision"], s=140, color="red", marker="*", zorder=3,
                   label=f"seçilen: {esik:.1f}")
        for e in (0.1, 0.5, 0.9):
            r = t_val[t_val["esik"] == e].iloc[0]
            ax.annotate(str(e), (r["recall"], r["precision"]), xytext=(4, 5), textcoords="offset points")
        ax.set(title=ad, xlabel="Recall", ylabel="Precision")
        ax.grid(alpha=.3)
        ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(CIKTI / "pr_grafigi.png", dpi=150)
    k = pd.DataFrame(kararlar)
    k.to_csv(CIKTI / "senaryo_karari.csv", index=False)
    print("\n=== Senaryo karar tablosu ===")
    print(k.drop(columns="gerekce").to_string(index=False, float_format="%.3f"))
    for satir in kararlar:
        print(f"- {satir['senaryo']}: {satir['gerekce']}")
    print("\nGrafik kaydedildi: outputs/pr_grafigi.png")
    return modeller


def yazdir(modeller, esik):
      # Kullanıcının girdiği eşiğin test setindeki sonucunu yazdırır
    print("(test seti sonuçları)")
    for ad, (y, p) in modeller:
        m = metrikler(y, p, esik)
        print(f"{ad:18s} eşik={esik:.2f} precision={m['precision']:.3f} recall={m['recall']:.3f} "
              f"TP={m['TP']} FP={m['FP']} FN={m['FN']} TN={m['TN']}")


def main():
    ap = argparse.ArgumentParser(description="Eşik ayarlama aracı")
    ap.add_argument("--esik", type=float, help="0 ile 1 arasında eşik")
    args = ap.parse_args()
    if args.esik is not None and not 0 <= args.esik <= 1:
        ap.error("eşik 0 ile 1 arasında olmalı")
    modeller = rapor()
    if args.esik is not None:
        yazdir(modeller, args.esik)
              print(f"{'':18s} {m['FN']} vaka kaçtı, {m['FP']} yanlış alarm var")
        return
    while True:
        try:
            girdi = input("\nEşik gir (0-1, çıkmak için q): ").strip().replace(",", ".")
        except (EOFError, KeyboardInterrupt):
            break
        if girdi.lower() == "q":
            break
        try:
            esik = float(girdi)
            if not 0 <= esik <= 1:
                raise ValueError
        except ValueError:
            print("Geçersiz değer.")
            continue
        yazdir(modeller, esik)


if __name__ == "__main__":
    main()
