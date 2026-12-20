# Pedoman anotasi sentimen

Penanggung jawab: B.

## 1. Tujuan

Memberi label sentimen pada ulasan aplikasi Mobile JKN sebagai standar acuan (gold standard) untuk menguji kualitas label lexicon InSet dan, bila perlu, sebagai data latih utama.

Yang dinilai adalah **perasaan pengguna terhadap aplikasi Mobile JKN**, bukan terhadap BPJS Kesehatan, rumah sakit, atau iuran secara umum.

## 2. Aturan umum

1. Anotasi dilakukan pada kolom `teks_ulasan` (teks asli), bukan teks hasil stemming.
2. Dua anotator mengisi **sendiri-sendiri**, tanpa berdiskusi dan tanpa melihat jawaban satu sama lain.
3. Label lexicon **tidak ditampilkan** kepada anotator.
4. Isi kolom hanya dengan: `positif`, `negatif`, atau `X` (huruf kecil untuk positif dan negatif, huruf besar untuk X).
5. Satu ulasan hanya boleh punya satu label.

## 3. Kelas dan definisi

| Label | Definisi | Tanda-tanda | Contoh |
|---|---|---|---|
| `positif` | Pengguna puas, terbantu, atau memuji aplikasi | membantu, mudah, bagus, lancar, terima kasih (tertuju ke aplikasi) | "Daftar antrean jadi gampang, tidak perlu ke kantor cabang. Sangat membantu." |
| `negatif` | Pengguna kecewa, kesulitan, atau mengeluh tentang aplikasi | gagal, error, tidak bisa, susah, lambat, ribet, kecewa | "Verifikasi wajah gagal terus, sudah 10 kali coba." |
| `X` | Tidak ada polaritas yang bisa dinilai, ulasan dibuang dari data sentimen | pertanyaan murni, spam, tidak bermakna, tidak menyangkut aplikasi | "Cara ganti faskes gimana ya?", "asdfgh" |

Tidak ada kelas netral. Ulasan yang tidak bisa dinilai diberi `X`.

## 4. Aturan kasus sulit

| No | Situasi | Aturan | Contoh |
|---|---|---|---|
| 1 | Campuran pujian dan keluhan | Ikuti **kesimpulan** ulasan (biasanya setelah "tapi", "namun", "sayangnya"). Jika seimbang, ikuti kalimat terakhir | "Fiturnya lengkap, tapi OTP sering tidak masuk." → `negatif` |
| 2 | Keluhan lama yang sudah membaik | Ikuti kondisi sekarang | "Dulu sering error, sekarang lancar." → `positif` |
| 3 | Sarkasme | Ikuti maksud sebenarnya | "Hebat sekali, seminggu OTP tidak masuk." → `negatif` |
| 4 | Saran atau permintaan karena ada masalah | `negatif` | "Tolong perbaiki OTP, sering gagal." → `negatif` |
| 5 | Saran atau harapan tanpa kekecewaan | `X` | "Semoga ada fitur cek jadwal dokter." → `X` |
| 6 | Pujian singkat yang jelas | `positif` | "bagus", "mantap", "sangat membantu" → `positif` |
| 7 | Keluhan singkat yang jelas | `negatif` | "ribet", "error terus" → `negatif` |
| 8 | Keluhan tentang RS, iuran, atau layanan lain, tanpa menyebut aplikasi | `X` | "Pelayanan di rumah sakit lambat." → `X` |
| 9 | Pertanyaan murni | `X` | "Bagaimana cara daftar?" → `X` |
| 10 | Pertanyaan yang jelas mengandung keluhan | `negatif` | "Kenapa OTP tidak pernah masuk?" → `negatif` |
| 11 | Spam, huruf acak, atau tidak berkaitan | `X` | "wkwk", "asdfgh" → `X` |
| 12 | Negasi ganda | Ikuti makna akhir | "Tidak ada yang tidak berfungsi." → `positif` |
| 13 | Bahasa daerah atau campuran yang tidak dipahami | `X` | |
| 14 (baru, v1.1) | Pujian, doa, atau ucapan terima kasih yang tidak menyebut aplikasi atau fiturnya | `X` | "Terima kasih, semoga sehat selalu." → `X` |
| 15 (baru, v1.1) | Pujian kepada petugas atau layanan (bukan aplikasi) | `X` | "Petugas kantor cabangnya ramah." → `X` |

Catatan untuk ulasan yang sulit: tetap pilih satu label dan tuliskan nomor aturan atau alasan singkat di kolom `catatan` (opsional). Catatan ini dipakai untuk memperbaiki pedoman.

## 5. Prosedur

1. **Uji coba** pada `anotasi_uji20.csv` (20 ulasan). Kedua anotator mengisi sendiri-sendiri.
2. Bandingkan hasilnya, diskusikan setiap perbedaan, lalu tambahkan atau perjelas aturan di bagian 4. Catat di riwayat revisi. Ulangi dengan 20 ulasan lain bila perbedaan masih banyak.
3. Setelah pedoman stabil, kedua anotator mengisi `anotasi_300.csv` (300 ulasan yang sama) secara mandiri.
4. Hitung Cohen's Kappa pada ulasan yang kedua anotator beri `positif` atau `negatif`. Laporkan juga persentase ulasan yang diberi `X` oleh salah satu atau kedua anotator.
5. Perbedaan label diselesaikan lewat diskusi berdasarkan pedoman ini sampai disepakati. Hasilnya menjadi **label emas**. Ulasan yang akhirnya `X` dikeluarkan.
6. **Ambang kesepakatan antaranotator: Cohen's Kappa ≥ 0,60.** Alasan: 0,61 sampai 0,80 dikategorikan kesepakatan "substansial" (Landis & Koch, 1977), tingkat minimal yang umum dianggap layak untuk label yang dipakai melatih model. Kappa dihitung dari file anotasi **mandiri sebelum diskusi**, bukan dari file yang sudah direvisi.
7. Hasil akhir ditulis di `label_manual` pada `label_final.csv`. Ulasan `X` tidak dimasukkan.
8. **Ambang kelayakan label lexicon InSet terhadap label emas.** Label lexicon boleh dipakai sebagai label utama untuk seluruh data hanya jika **ketiga syarat** ini terpenuhi pada ulasan berlabel emas (ulasan dengan skor lexicon 0 dihitung salah):
   - akurasi ≥ 0,80;
   - Cohen's Kappa lexicon vs label emas ≥ 0,60 (sama dengan ambang antaranotator, supaya lexicon dinilai seketat manusia);
   - F1 kelas positif ≥ 0,60 (kelas yang lebih sedikit, agar lexicon tidak lolos hanya dengan menebak kelas mayoritas).

   Alasan angka: (a) akurasi saja menyesatkan karena kelas tidak seimbang. Menebak semua ulasan `negatif` sudah menghasilkan akurasi sama dengan proporsi kelas negatif pada label emas (sekitar 67%), jadi 0,80 berarti sekitar 13 poin di atas tebakan sembarang; (b) label ini akan melatih model, dan noise label 20% atau lebih dianggap terlalu tinggi; (c) dengan 267 ulasan, galat sampling akurasi sekitar ±5 poin, sehingga ambang tidak ditetapkan terlalu mepet.
9. **Aturan keputusan.** Jika ketiga syarat pada langkah 8 terpenuhi, label utama = label lexicon untuk seluruh data. Jika salah satu tidak terpenuhi, label utama = label manual, dengan anotasi diperluas secara bertahap sampai sekitar 1.000 sampai 2.000 ulasan (jumlah akhir mengikuti kemampuan waktu anotator), memakai prosedur dan pedoman yang sama. Lexicon tetap dilaporkan sebagai pembanding.

Jangan mengubah ambang atau aturan setelah melihat hasil.

## 6. Hasil yang sudah diperoleh

| Pengukuran | Hasil |
|---|---|
| Kappa uji coba 20 ulasan (mandiri) | 0,802 |
| Kappa 300 ulasan (mandiri, sebelum diskusi) | 0,829 (lolos ambang 0,60) |
| Label emas | 911 ulasan dipakai ( 575 negatif, 336 positif), sisanya `X` |
| Lexicon vs label emas: cakupan | 89,5% (815 dari 911 punya skor ≠ 0) |
| Lexicon vs label emas: akurasi (skor 0 dianggap salah) | 0,658 |
| Lexicon vs label emas: Cohen's Kappa | 0,213 |
| Lexicon vs label emas: recall positif / negatif | 0,18 / 0,99 |
| Keputusan | Tidak lolos. Label utama = label manual yang diperluas |

## Rujukan

Landis, J. R., & Koch, G. G. (1977). The measurement of observer agreement for categorical data. *Biometrics, 33*(1), 159–174.
