Project Akhir Pemrosesan Teks, Semester Gasal 2026/2027.

Data: ulasan aplikasi Mobile JKN dari Google Play Store (7 Januari sampai 31 Oktober 2026).

## Cara menyiapkan
    python -m venv .venv
    .venv\Scripts\activate        (Windows)  |  source .venv/bin/activate (Mac/Linux)
    pip install -r requirements.txt

Jalankan semua notebook dari folder `notebooks/`.

## Urutan menjalankan
01 scraping -> 02 preprocessing -> 03 pelabelan -> 04 fitur -> 05 topik
-> 06 sentimen -> 07 pemetaan dan evaluasi -> 08 notebook gabungan (ringkasan akhir)

Catatan:
- 01 hanya arsip. Data mentah sudah dibekukan di `data/raw/`, jangan dijalankan ulang.
- Notebook 04 melatih FastText. Menjalankannya ulang bisa mengubah angka sedikit, jadi hasil di
  06, 07, dan 08 harus dijalankan ulang bersamaan.

## Struktur singkat
- `data/` : raw (mentah), interim (ulasan bersih), labels (anotasi), processed (fitur dan hasil)
- `notebooks/` : 01 sampai 08
- `src/` : `preprocessing.py` (tahap preprocessing) dan `labeling.py` (lexicon, label emas, Kappa)
- `resources/` : kamus InSet dan kamus slang
- `reports/` : `figures/` dan `tables/` untuk laporan
- `models/` : model tersimpan (tidak di-commit)

## Pembagian tugas
Najwa: preprocessing | Zaqia: pelabelan dan anotasi | Reva: fitur dan topik | Syifa: sentimen, evaluasi, pemetaan