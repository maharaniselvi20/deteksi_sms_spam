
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

# Lokasi folder proyek
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "dataset_sms_spam.csv"
MODEL_DIR = BASE_DIR / "model"

MODEL_DIR.mkdir(exist_ok=True)

# Membaca dataset
data = pd.read_csv(DATASET_PATH)

X = data["teks"]
y = data["label"]

# Membagi dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Membuat pipeline model
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])

# Training model
model.fit(X_train, y_train)

# Prediksi dan evaluasi
prediksi = model.predict(X_test)

akurasi = accuracy_score(y_test, prediksi)

labels = sorted(y.unique().tolist())

report = classification_report(
    y_test,
    prediksi,
    labels=labels,
    output_dict=True,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    prediksi,
    labels=labels
)

# Menyimpan model
with open(MODEL_DIR / "model_spam.pkl", "wb") as file:
    pickle.dump(model, file)

# Menyimpan evaluasi dengan struktur yang dibaca app.py
evaluasi = {
    "akurasi": float(akurasi),
    "jumlah_dataset": int(len(data)),
    "data_training": int(len(X_train)),
    "data_testing": int(len(X_test)),
    "labels": [int(label) for label in labels],
    "classification_report": report,
    "confusion_matrix": matrix.tolist()
}

with open(MODEL_DIR / "evaluasi_model.json", "w", encoding="utf-8") as file:
    json.dump(evaluasi, file, indent=4)

# Menampilkan hasil
print("HASIL PELATIHAN MODEL")
print("----------------------")
print("Jumlah dataset:", len(data))
print("Data training:", len(X_train))
print("Data testing:", len(X_test))
print("Akurasi:", round(akurasi * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, prediksi, zero_division=0))

print("\nConfusion Matrix:")
print(matrix)

print("\nModel berhasil disimpan!")
print("Evaluasi berhasil disimpan!")
