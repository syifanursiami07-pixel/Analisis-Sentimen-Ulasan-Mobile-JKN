# Kontrak data (jangan diubah sepihak)

data/raw/mobile_jkn_ulasan_mentah.csv : id_ulasan, tanggal, teks_ulasan
data/interim/ulasan_bersih.csv        : id_ulasan, tanggal, teks_ulasan, teks_sentimen, teks_topik
data/labels/label_final.csv           : id_ulasan, label_lexicon, label_manual, label_final, split
data/results/topik_per_ulasan.csv     : id_ulasan, topik_lda, prob_lda, topik_nmf
data/results/prediksi_sentimen.csv    : id_ulasan, fitur, model, prediksi

Nilai label: positif / negatif (huruf kecil semua)
Ulasan tanpa polaritas (pertanyaan, spam, tak bermakna) tidak masuk label_final.csv
Kunci penghubung semua file: id_ulasan
