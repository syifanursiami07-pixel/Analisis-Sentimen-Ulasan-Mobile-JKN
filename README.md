Project Akhir Pemrosesan Teks, Semester Gasal 2026/2027.

Analisis sentimen dan topik ulasan aplikasi Mobile JKN dari Google Play Store
(7 Januari sampai 31 Oktober 2026). Data: 12.000 ulasan mentah, 8.531 ulasan unik
setelah pembersihan, 8.527 di antaranya punya teks sentimen.

## Cara menyiapkan
Python 3.12 (versi yang dipakai saat pengembangan).

    python -m venv .venv
    .venv\Scripts\activate        (Windows)  |  source .venv/bin/activate (Mac/Linux)
    pip install -r requirements.txt

Jalankan semua notebook dari folder `notebooks/`.

`torch` dan `transformers` hanya diperlukan untuk menjalankan RoBERTa di notebook 04b
untuk pertama kali (unduhan besar dan butuh internet). Hasilnya sudah disimpan di
`data/processed/roberta_hasil.csv`, jadi notebook lain tidak membutuhkannya.

## Urutan menjalankan
01 scraping -> 02 preprocessing -> 03 pelabelan manual -> 04 fitur -> 04b pelabelan otomatis
-> 05 topik -> 06 sentimen -> 07 pemetaan dan evaluasi -> 08 notebook gabungan (ringkasan akhir)

## Alur pelabelan dan klasifikasi sentimen
1. Notebook 03: anotasi manual oleh dua anotator, Kappa antar-anotator, dan perbandingan dengan
   lexicon InSet. Hasilnya label_emas_gabungan.csv (1.020 baris; yang ada di korpus bersih: 847 positif/negatif dan 98 X).
2. Notebook 04b: 847 label manual dibagi menjadi manual-latih (507), validasi (170), dan uji (170),
   lalu dikunci di `data/labels/pembagian_data.csv`. Ulasan yang belum dinilai (7.582) diberi label
   oleh dua juri: RoBERTa dan SVM (dilatih hanya dari manual-latih). Label lolos bila keduanya sepakat
   (ambang skor RoBERTa dipilih dari data, hasilnya 0,0). Yang tidak lolos masuk antrean manual,
   dan 200 sampel yang lolos diaudit manusia. Semuanya digabung di `data/labels/dataset_lengkap.csv`.
3. Notebook 06: model dilatih pada split latih, dipilih dengan data validasi, dan data uji dipakai
   satu kali untuk model terpilih.
4. Notebook 07 dan 08: pemetaan topik x sentimen memakai label akhir dari `dataset_lengkap.csv`
   (ulasan berlabel X dikeluarkan).

Aturan yang dijaga:
- Validasi dan uji hanya berisi label manual. Label otomatis hanya masuk training.
- Model dipilih dari validasi, bukan dari skor uji.
- Ulasan berlabel X tidak pernah dilabeli otomatis.
- Kualitas label otomatis dilaporkan dari cakupan, akurasi pada label manual, dan audit sampel.

## Hasil utama
Angka acuan ada di notebook 08.
- Topik: LDA k=6 (coherence 0,6414) dan NMF k=5 (0,5768).
- Berlabel akhir 7.905 ulasan (621 dikeluarkan karena X, 1 belum berlabel, 90 tanpa teks topik).
- Model sentimen akhir: Naive Bayes + TF-IDF + SMOTE, akurasi uji 95,9% pada 170 data uji.

## Catatan penting
- 01 hanya arsip. Data mentah sudah dibekukan di `data/raw/`, jangan dijalankan ulang.
- 04 melatih FastText. Jangan dijalankan ulang: fitur bisa berubah, SVM juri di 04b ikut bergeser,
  dan semua angka di 06 sampai 08 berubah. File hasil 04b tidak ditimpa, sehingga bisa tidak sinkron.
- 04b tidak menimpa file yang sudah ada (pembagian, label otomatis, antrean, audit) karena bisa sedang
  diisi anotator. Sel 11 membaca hasil anotasi dari `data/labels/anotasi_excel/`.
- Kalau perlu mengulang, jalankan 05, 06, 07, 08 berurutan dan jangan lewati sel.
- Jangan commit file bernama berakhiran `_1` atau kode acak (misalnya `07_..._c32d0b`).
  Kembalikan ke nama asli lebih dulu.

## Struktur singkat
- `data/` : raw (mentah), interim (ulasan bersih), labels (anotasi, pembagian, label otomatis,
  dataset lengkap), processed (fitur dan hasil)
- `notebooks/` : 01 sampai 08, termasuk 04b
- `src/` : `preprocessing.py` (tahap preprocessing) dan `labeling.py` (lexicon, label emas, Kappa).
  Kedua file wajib ada karena dipakai notebook.
- `resources/` : kamus InSet dan kamus slang
- `reports/` : `figures/` dan `tables/` untuk laporan
- `models/` : model tersimpan (tidak di-commit)

## Pembagian tugas
Najwa: preprocessing & pelabelan | Zaqia: pelabelan dan anotasi | Reva: fitur dan topik | Syifa: sentimen, evaluasi, pemetaan