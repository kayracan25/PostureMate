import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Veri setini yükle
df = pd.read_csv("durus_verisi.csv")

# Özellikler (X) ve hedef etiket (y)
X = df.drop("etiket", axis=1)
y = df["etiket"]

# %80 eğitim, %20 test olacak şekilde ayır
# stratify=y ile iki sınıfın (0 ve 1) eğitim ve testteki oranı korunur
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Toplam veri: {len(df)}")
print(f"Eğitim seti: {len(X_train)} | Test seti: {len(X_test)}")
print("\nÖzellik sütunları:", list(X.columns))

modeller = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=42))
    ]),
    "Random Forest": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
}

en_iyi_isim = None
en_iyi_skor = 0.0
en_iyi_model = None

for isim, pipeline in modeller.items():
    pipeline.fit(X_train, y_train)
    tahminler = pipeline.predict(X_test)
    skor = accuracy_score(y_test, tahminler) #Doğru tahminlerin, test sayısına oranı.

    print(f"=== {isim} ===")
    print(f"Doğruluk (Accuracy): %{skor * 100:.2f}")
    print("\nKarmaşıklık Matrisi (Confusion Matrix):")
    print(confusion_matrix(y_test, tahminler))
    print("\nSınıflandırma Raporu:")
    print(classification_report(y_test, tahminler, target_names=["Dik (0)", "Kambur (1)"]))
    print("-" * 45)

    if skor > en_iyi_skor:
        en_iyi_skor = skor
        en_iyi_isim = isim
        en_iyi_model = pipeline

print(f"Seçilen en iyi model: {en_iyi_isim} (Doğruluk: %{en_iyi_skor * 100:.2f})")
# Modeli diske kaydet (3. günde canlı kamera sisteminde kullanılacak)
MODEL_DOSYASI = "durus_modeli.pkl"
joblib.dump(en_iyi_model, MODEL_DOSYASI)
print(f"Model başarıyla kaydedildi: {MODEL_DOSYASI}")


# Kaydedilen modeli geri yükleyip rastgele birkaç test örneğiyle doğrula
yuklenen_model = joblib.load(MODEL_DOSYASI)
ornek_tahminler = yuklenen_model.predict(X_test.head(5))
ornek_olasiliklar = yuklenen_model.predict_proba(X_test.head(5))

print("\n=== Örnek Test Tahminleri ===")
for gercek, tahmin, olasilik in zip(y_test.head(5), ornek_tahminler, ornek_olasiliklar):
    etiket_yazi = "Dik" if tahmin == 0 else "Kambur"
    guven = max(olasilik) * 100
    print(f"Gerçek: {gercek} | Tahmin: {tahmin} ({etiket_yazi}) | Güven: %{guven:.1f}")
