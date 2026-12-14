from pathlib import Path
import json
import sqlite3
from datetime import datetime

import joblib
from flask import Flask, render_template, request, redirect, url_for, flash

from preprocessing import preprocess_text

app = Flask(__name__)
app.secret_key = "ganti-dengan-secret-key-sendiri"

MODEL_DIR = Path("model")
DB_PATH = Path("model/riwayat.db")

# Model harus sudah dilatih sebelum website dijalankan.
MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
    raise FileNotFoundError(
        "Model belum tersedia. Jalankan python train_model.py terlebih dahulu."
    )

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

def get_connection():
    """Membuka koneksi database SQLite untuk menyimpan riwayat analisis."""
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection

def initialize_database():
    """Membuat tabel riwayat jika tabel belum tersedia."""
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                review TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

initialize_database()

def predict_sentiment(review):
    """Memproses teks baru dan meminta model memprediksi sentimennya."""
    cleaned_review = preprocess_text(review)

    if not cleaned_review.strip():
        raise ValueError("Teks ulasan tidak memiliki kata yang bisa dianalisis.")

    # Menggunakan vectorizer yang sama dengan saat model dilatih.
    transformed_text = vectorizer.transform([cleaned_review])
    prediction = model.predict(transformed_text)[0]

    # Confidence adalah probabilitas kelas tertinggi dari model.
    probabilities = model.predict_proba(transformed_text)[0]
    confidence = float(max(probabilities)) * 100

    return prediction, confidence

@app.route("/")
def index():
    """Menampilkan halaman utama dan form input ulasan."""
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """Menerima ulasan, menjalankan prediksi, lalu menyimpan hasilnya."""
    review = request.form.get("review", "").strip()

    if not review:
        flash("Masukkan ulasan makanan terlebih dahulu.", "error")
        return redirect(url_for("index"))

    try:
        sentiment, confidence = predict_sentiment(review)

        with get_connection() as connection:
            cursor = connection.execute(
                """INSERT INTO history (review, sentiment, confidence, created_at)
                   VALUES (?, ?, ?, ?)""",
                (
                    review,
                    sentiment,
                    confidence,
                    datetime.now().strftime("%d-%m-%Y %H:%M")
                )
            )
            history_id = cursor.lastrowid

        return redirect(url_for("result", result_id=history_id))

    except ValueError as error:
        flash(str(error), "error")
        return redirect(url_for("index"))

@app.route("/hasil/<int:result_id>")
def result(result_id):
    """Menampilkan hasil prediksi yang sudah tersimpan di database."""
    with get_connection() as connection:
        result_data = connection.execute(
            "SELECT * FROM history WHERE id = ?", (result_id,)
        ).fetchone()

    if result_data is None:
        flash("Hasil analisis tidak ditemukan.", "error")
        return redirect(url_for("index"))

    return render_template("hasil.html", result=result_data)

@app.route("/dashboard")
def dashboard():
    """Mengambil ringkasan sentimen dan riwayat untuk dashboard."""
    with get_connection() as connection:
        total = connection.execute(
            "SELECT COUNT(*) FROM history"
        ).fetchone()[0]

        counts = connection.execute(
            "SELECT sentiment, COUNT(*) AS total FROM history GROUP BY sentiment"
        ).fetchall()

        recent = connection.execute(
            "SELECT * FROM history ORDER BY id DESC LIMIT 8"
        ).fetchall()

    summary = {"positif": 0, "negatif": 0, "netral": 0}
    for row in counts:
        summary[row["sentiment"]] = row["total"]

    # Membaca metrik evaluasi model dari hasil train_model.py.
    evaluation_path = MODEL_DIR / "evaluation.json"
    evaluation = {}
    if evaluation_path.exists():
        with open(evaluation_path, encoding="utf-8") as file:
            evaluation = json.load(file)

    return render_template(
        "dashboard.html",
        total=total,
        summary=summary,
        recent=recent,
        evaluation=evaluation
    )

if __name__ == "__main__":
    # debug=True hanya untuk pengembangan lokal, bukan untuk server produksi.
    app.run(debug=True)
