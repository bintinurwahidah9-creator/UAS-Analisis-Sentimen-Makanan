import re
import html
import pandas as pd
from functools import lru_cache
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Membuat objek stemming dan stopword sekali saja.
stemmer = StemmerFactory().create_stemmer()
stopword_factory = StopWordRemoverFactory()
stop_words = set(stopword_factory.get_stop_words())

# Mempertahankan kata negasi agar makna sentimen tidak berubah.
for kata in ["tidak", "bukan", "belum", "jangan", "kurang", "tanpa"]:
    stop_words.discard(kata)

NORMALIZATION = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak",
    "enggak": "tidak", "ngga": "tidak", "tdk": "tidak",
    "bgt": "banget", "bangett": "banget",
    "enakkk": "enak", "mantapp": "mantap",
    "mkn": "makan", "minum2": "minum"
}

def clean_text(text):
    """Membersihkan teks ulasan."""
    text = html.unescape(str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zA-ZÀ-ÿ\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def normalize_text(text):
    """Menormalkan kata tidak baku."""
    return " ".join(
        NORMALIZATION.get(word, word) for word in text.split()
    )

@lru_cache(maxsize=50000)
def stem_word(word):
    """Menyimpan hasil stemming agar kata yang sama tidak diproses ulang."""
    return stemmer.stem(word)

def preprocess_text(text):
    """Cleaning, normalisasi, tokenisasi, stopword removal, stemming."""
    text = clean_text(text)
    text = normalize_text(text)

    # Tokenisasi.
    tokens = text.split()

    # Menghapus stopword dan kata terlalu pendek.
    tokens = [
        word for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    # Stemming menggunakan cache.
    tokens = [stem_word(word) for word in tokens]

    return " ".join(tokens)

def preprocess_series(series):
    """Preprocessing seluruh ulasan."""
    return series.fillna("").astype(str).apply(preprocess_text)
