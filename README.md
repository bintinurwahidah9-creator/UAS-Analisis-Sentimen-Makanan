
# Analisis Sentimen Ulasan Makanan

## Deskripsi
Proyek ini merupakan aplikasi analisis sentimen ulasan makanan menggunakan Natural Language Processing (NLP). Sistem digunakan untuk mengolah teks ulasan dan mengklasifikasikan sentimen menggunakan algoritma Multinomial Naive Bayes.

## Tujuan
Menganalisis pendapat pelanggan berdasarkan ulasan makanan secara otomatis.

## Teknologi yang Digunakan
- Python
- Flask
- Pandas
- Scikit-learn
- NLTK
- TF-IDF
- Multinomial Naive Bayes
- HTML dan CSS

## Struktur Folder
- app.py : Program utama aplikasi web.
- train_model.py : Proses pelatihan model.
- prepare_dataset.py : Persiapan dataset.
- preprocessing.py : Pengolahan teks.
- dataset/ : Menyimpan dataset ulasan makanan.
- model/ : Menyimpan model hasil pelatihan.
- static/ : File CSS.
- templates/ : Tampilan aplikasi web.

## Instalasi

1. Clone repository:

   git clone https://github.com/bintinurwahidah9-creator/UAS-Analisis-Sentimen-Makanan.git

2. Masuk ke folder proyek:

   cd UAS-Analisis-Sentimen-Makanan

3. Instal library:

   pip install -r requirements.txt

4. Jalankan aplikasi:

   python app.py

5. Buka alamat lokal yang ditampilkan Flask pada browser.

## Dataset
Dataset yang digunakan merupakan data ulasan makanan.

Sumber dataset: [Masukkan tautan sumber dataset di sini]

## Metode
1. Preprocessing teks.
2. Ekstraksi fitur menggunakan TF-IDF.
3. Klasifikasi menggunakan Multinomial Naive Bayes.
4. Evaluasi hasil klasifikasi.

## Evaluasi
Akurasi model berdasarkan hasil pengujian yang diperoleh adalah 58,33%.

## Pengembang
Nama: Binti Nur Wahidah
Program Studi: D3 Manajemen Informatika
