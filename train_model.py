from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_sample_weight

from preprocessing import preprocess_series

# Menentukan lokasi dataset, model, dan hasil evaluasi.
DATA_PATH = Path("dataset/ulasan_makanan.csv")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

# Membaca dataset yang sudah memiliki kolom ulasan dan sentimen.
if not DATA_PATH.exists():
    raise FileNotFoundError(
        "dataset/ulasan_makanan.csv belum ada. "
        "Jalankan prepare_dataset.py terlebih dahulu."
    )

df = pd.read_csv(DATA_PATH)

# Menghapus data yang kosong dan membersihkan format kolom.
df = df.dropna(subset=["ulasan", "sentimen"])
df["ulasan"] = df["ulasan"].astype(str).str.strip()
df["sentimen"] = df["sentimen"].astype(str).str.lower().str.strip()

# Mempertahankan ulasan yang valid dan tiga kelas sentimen.
df = df[df["ulasan"].str.len() > 2]
df = df[df["sentimen"].isin(["positif", "negatif", "netral"])]

if df["sentimen"].nunique() < 2:
    raise ValueError("Dataset harus memiliki minimal dua kelas sentimen.")

# Menampilkan distribusi kelas sebelum training.
print("\n===== DISTRIBUSI DATASET =====")
print(df["sentimen"].value_counts())

# Melakukan preprocessing terhadap seluruh ulasan.
print("\nMemulai preprocessing teks...")
X = preprocess_series(df["ulasan"])
y = df["sentimen"]

# Memeriksa jumlah data pada setiap kelas.
class_counts = y.value_counts()

if class_counts.min() < 2:
    raise ValueError(
        "Ada kelas sentimen dengan kurang dari 2 data. "
        "Tambahkan data untuk setiap kelas sebelum training."
    )

# Membagi dataset menjadi data training dan testing.
# Stratify menjaga proporsi kelas pada kedua bagian.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n===== PEMBAGIAN DATA =====")
print(f"Jumlah seluruh data : {len(df)}")
print(f"Data training       : {len(X_train)}")
print(f"Data testing        : {len(X_test)}")

# Mengubah teks menjadi fitur numerik menggunakan TF-IDF.
# Vectorizer hanya mempelajari data training.
print("\nMemulai proses TF-IDF...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Menghitung bobot data agar kelas yang sedikit lebih diperhatikan.
sample_weights = compute_sample_weight(
    class_weight="balanced",
    y=y_train
)

# Melatih model klasifikasi Multinomial Naive Bayes.
print("\nMemulai pelatihan model...")

model = MultinomialNB(alpha=0.5)

model.fit(
    X_train_tfidf,
    y_train,
    sample_weight=sample_weights
)

# Menguji model menggunakan data testing.
print("\nMelakukan pengujian model...")

predictions = model.predict(X_test_tfidf)

# Menghitung nilai evaluasi model.
accuracy = accuracy_score(y_test, predictions)

report = classification_report(
    y_test,
    predictions,
    output_dict=True,
    zero_division=0
)

print("\n===== HASIL EVALUASI MODEL =====")
print(f"Jumlah seluruh data : {len(df)}")
print(f"Data training       : {len(X_train)}")
print(f"Data testing        : {len(X_test)}")
print(f"Accuracy            : {accuracy:.4f}")
print(f"Accuracy (%)        : {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# Menyimpan model hasil pelatihan.
joblib.dump(
    model,
    MODEL_DIR / "sentiment_model.pkl"
)

# Menyimpan TF-IDF vectorizer.
joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer.pkl"
)

# Menyimpan hasil evaluasi dalam format JSON.
with open(
    MODEL_DIR / "evaluation.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        {
            "accuracy": accuracy,
            "report": report,
            "total_data": int(len(df)),
            "training_data": int(len(X_train)),
            "testing_data": int(len(X_test)),
            "class_distribution": {
                str(k): int(v)
                for k, v in y.value_counts().items()
            }
        },
        file,
        ensure_ascii=False,
        indent=4
    )

# Membuat confusion matrix untuk melihat hasil prediksi.
labels = ["negatif", "netral", "positif"]

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="YlGn",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Confusion Matrix - Analisis Sentimen")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.tight_layout()

# Menyimpan gambar confusion matrix.
plt.savefig(
    MODEL_DIR / "confusion_matrix.png",
    dpi=160
)

plt.close()

print("\n===== PROSES SELESAI =====")
print("Model berhasil disimpan.")
print("Vectorizer berhasil disimpan.")
print("Evaluasi berhasil disimpan.")
print("Confusion matrix berhasil dibuat.")
