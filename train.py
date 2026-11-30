
import pandas as pd
import pickle
import json
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "dataset_sms_spam.csv"
MODEL_DIR = BASE_DIR / "model"

MODEL_DIR.mkdir(exist_ok=True)

NAMA_LABEL = {
    0: "NORMAL",
    1: "PENIPUAN",
    2: "SPAM"
}

# ==========================================
# 2. MEMBACA DATASET
# ==========================================

data = pd.read_csv(DATASET_PATH)

print("Jumlah data saat dibaca:", len(data))
print("Teks kosong:", data["teks"].isna().sum())
print("Label kosong:", data["label"].isna().sum())

data["teks"] = data["teks"].astype(str).str.strip()
data["label"] = pd.to_numeric(data["label"], errors="coerce")

data = data.dropna(subset=["teks", "label"])
data["label"] = data["label"].astype(int)

# Pastikan hanya tiga label yang digunakan
if not set(data["label"].unique()).issubset({0, 1, 2}):
    raise ValueError("Dataset harus menggunakan label 0, 1, dan 2.")

if set(data["label"].unique()) != {0, 1, 2}:
    raise ValueError("Dataset harus memiliki ketiga kategori: 0, 1, dan 2.")

print("DISTRIBUSI DATASET")
print(data["label"].map(NAMA_LABEL).value_counts())

X = data["teks"]
y = data["label"]

# ==========================================
# 3. MEMBAGI DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# 4. MEMBUAT MODEL
# ==========================================

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# ==========================================
# 5. TRAINING
# ==========================================

model.fit(X_train, y_train)

# ==========================================
# 6. EVALUASI
# ==========================================

prediksi = model.predict(X_test)

# ==========================================
# MENYIMPAN DATA MENTAH HASIL PENGUJIAN
# ==========================================

hasil_pengujian = pd.DataFrame({
    "pesan_sms": X_test,
    "label_aktual": y_test.map(NAMA_LABEL),
    "hasil_prediksi": pd.Series(
        prediksi, index=X_test.index
    ).map(NAMA_LABEL)
})

hasil_pengujian["status"] = (
    hasil_pengujian["label_aktual"]
    == hasil_pengujian["hasil_prediksi"]
).map({True: "BENAR", False: "SALAH"})

hasil_pengujian.to_csv(
    MODEL_DIR / "hasil_pengujian_229_sms.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Data mentah pengujian berhasil disimpan!")

akurasi = accuracy_score(y_test, prediksi)

labels = [0, 1, 2]
target_names = ["NORMAL", "PENIPUAN", "SPAM"]

report = classification_report(
    y_test,
    prediksi,
    labels=labels,
    target_names=target_names,
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    prediksi,
    labels=labels
)

# ==========================================
# 7. MENYIMPAN MODEL
# ==========================================

with open(MODEL_DIR / "model_spam.pkl", "wb") as file:
    pickle.dump(model, file)

evaluasi = {
    "akurasi": float(akurasi),
    "jumlah_dataset": int(len(data)),
    "data_training": int(len(X_train)),
    "data_testing": int(len(X_test)),
    "labels": labels,
    "classification_report": report,
    "confusion_matrix": matrix.tolist()
}

with open(
    MODEL_DIR / "evaluasi_model.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(evaluasi, file, indent=4)

# ==========================================
# 8. HASIL
# ==========================================

print("\nHASIL PELATIHAN MODEL")
print("----------------------")
print("Jumlah dataset:", len(data))
print("Data training:", len(X_train))
print("Data testing:", len(X_test))
print("Akurasi:", round(akurasi * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    prediksi,
    labels=labels,
    target_names=target_names,
    zero_division=0
))

print("\nCONFUSION MATRIX")
print(matrix)

print("\nModel berhasil disimpan!")
print("Evaluasi berhasil disimpan!")
