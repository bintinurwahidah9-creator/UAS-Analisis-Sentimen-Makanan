from pathlib import Path
import pandas as pd

# Letakkan file asli yang diunduh dari Zenodo di folder dataset:
# raw_houma.csv dan raw_all_outlets.csv.
# Script ini mengubah format sumber menjadi ulasan_makanan.csv.

DATA_DIR = Path("dataset")
INPUT_FILES = [
    DATA_DIR / "raw_houma.csv",
    DATA_DIR / "raw_all_outlets.csv",
]
OUTPUT_FILE = DATA_DIR / "ulasan_makanan.csv"

frames = []

for file_path in INPUT_FILES:
    if file_path.exists():
        # File sumber Zenodo menggunakan kolom name, review_text, review_rating.
        df = pd.read_csv(file_path)
        required = {"review_text", "review_rating"}

        if not required.issubset(df.columns):
            raise ValueError(
                f"Kolom pada {file_path.name} tidak sesuai. "
                "Dibutuhkan review_text dan review_rating."
            )

        frames.append(df[["review_text", "review_rating"]].copy())

if not frames:
    raise FileNotFoundError(
        "File sumber belum ditemukan. Unduh dua CSV Zenodo, "
        "lalu simpan sebagai raw_houma.csv dan raw_all_outlets.csv "
        "di dalam folder dataset."
    )

data = pd.concat(frames, ignore_index=True)

# Mengubah rating menjadi angka dan membuang data tanpa teks/rating.
data["review_rating"] = pd.to_numeric(data["review_rating"], errors="coerce")
data["review_text"] = data["review_text"].fillna("").astype(str).str.strip()
data = data.dropna(subset=["review_rating"])
data = data[data["review_text"].str.len() > 2]

# Hanya memakai rating 1 sampai 5 agar aturan label jelas.
data = data[data["review_rating"].between(1, 5)]

# Menghapus ulasan duplikat.
data = data.drop_duplicates(subset=["review_text"]).copy()

# Aturan pelabelan berbasis rating:
# 1-2 = negatif, 3 = netral, 4-5 = positif.
def rating_to_sentiment(rating):
    if rating <= 2:
        return "negatif"
    if rating == 3:
        return "netral"
    return "positif"

data["sentimen"] = data["review_rating"].apply(rating_to_sentiment)
data = data.rename(columns={"review_text": "ulasan"})

# Menyimpan hanya kolom yang diperlukan untuk pelatihan model.
data[["ulasan", "sentimen"]].to_csv(
    OUTPUT_FILE, index=False, encoding="utf-8-sig"
)

print("Dataset berhasil disiapkan.")
print(f"Jumlah data bersih: {len(data)}")
print("\nDistribusi sentimen:")
print(data["sentimen"].value_counts())
print(f"\nFile tersimpan di: {OUTPUT_FILE}")
