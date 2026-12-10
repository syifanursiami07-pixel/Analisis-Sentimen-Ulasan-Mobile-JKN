"""
Sampel tambahan anotasi manual (acak, tanpa duplikat) + pembagian tugas + lembar kerja xlsx.
Jalankan dari root proyek:
  python sampling.py --exclude label_emas_300.csv anotasi_uji20_mandiri.csv --n 700 --overlap 120

Aturan:
  1. Pool = data/interim/ulasan_bersih.csv.
  2. Ulasan yang sudah dilabeli (id ATAU teks ternormalisasi sama) dikeluarkan.
  3. Pengambilan acak per baris (seed 42); teks ternormalisasi yang sama hanya diambil sekali.
     Label hasil anotasi disalin ke semua baris duplikat lewat peta_duplikat.csv.
     Split train/test HARUS per kelompok duplikat (id_wakil).
  4. Bagian tumpang tindih (dikerjakan keduanya) dipilih acak dari sampel.
  5. Lembar kerja: urutan diacak, tanpa label lexicon (hindari anchoring).
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation

ap = argparse.ArgumentParser()
ap.add_argument("--clean", default="data/interim/ulasan_bersih.csv")
ap.add_argument("--exclude", nargs="*", default=[], help="CSV label lama (sep ';' atau ',', kolom id_ulasan)")
ap.add_argument("--n", type=int, default=700)
ap.add_argument("--overlap", type=int, default=120)
ap.add_argument("--labels", default="positif,negatif,X", help="pilihan dropdown, pisah koma")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="anotasi_tambahan")
a = ap.parse_args()

df = pd.read_csv(a.clean)
df["kunci"] = df["teks_norm"].str.strip().str.lower()
out = Path(a.out); out.mkdir(exist_ok=True, parents=True)

# --- 2. keluarkan yang sudah dilabeli
ids_old = set()
for f in a.exclude:
    o = pd.read_csv(f, sep=None, engine="python", encoding="utf-8-sig")
    ids_old |= set(o["id_ulasan"].astype(int))
kunci_old = set(df.loc[df.id_ulasan.isin(ids_old), "kunci"])
pool = df[~df.id_ulasan.isin(ids_old) & ~df.kunci.isin(kunci_old)]
print(f"Id lama: {len(ids_old)} | baris dikeluarkan (termasuk duplikat teks): {len(df)-len(pool)} | pool: {len(pool)}")

# --- 3. acak per baris, ambil kemunculan pertama tiap teks
rng = np.random.default_rng(a.seed)
sampel = pool.sample(frac=1, random_state=a.seed).drop_duplicates("kunci").head(a.n).copy()
sampel["n_duplikat_korpus"] = df["kunci"].map(df["kunci"].value_counts()).loc[sampel.index].values

# --- 4. pembagian tugas
idx = rng.permutation(len(sampel))
n_a = (len(sampel) - a.overlap) // 2
tugas = np.empty(len(sampel), dtype=object)
tugas[idx[:a.overlap]] = "keduanya"
tugas[idx[a.overlap:a.overlap + n_a]] = "najwa"
tugas[idx[a.overlap + n_a:]] = "zaqia"
sampel["penugasan"] = tugas

master = sampel[["id_ulasan", "tanggal", "teks_ulasan", "teks_norm", "n_duplikat_korpus", "penugasan"]]
master.to_csv(out / "sampel_master.csv", index=False)

wakil = sampel.set_index("kunci")["id_ulasan"]
peta = df[df.kunci.isin(wakil.index)][["id_ulasan", "kunci"]].copy()
peta["id_wakil"] = peta["kunci"].map(wakil)
peta[["id_ulasan", "id_wakil"]].to_csv(out / "peta_duplikat.csv", index=False)

# --- 5. lembar kerja xlsx
F = "Arial"; thin = Side(style="thin", color="BBBBBB"); bd = Border(left=thin, right=thin, top=thin, bottom=thin)

def tulis(nama):
    d = master[master.penugasan.isin(["keduanya", nama])]
    d = d.sample(frac=1, random_state=a.seed + (1 if nama == "najwa" else 2))[["id_ulasan", "teks_ulasan"]].reset_index(drop=True)
    wb = Workbook(); ws0 = wb.active; ws0.title = "Petunjuk"
    baris = [
        ("Lembar anotasi sentimen Mobile JKN (Pedoman anotasi v1.1, 2 kelas)", True), (f"Anotator: {nama.capitalize()}", False), ("", False),
        ("Cara mengisi", True),
        ("1. Buka sheet 'Anotasi'. Baca kolom teks_ulasan (teks asli, bukan hasil preprocessing).", False),
        (f"2. Isi kolom label_manual (sel kuning) dari dropdown: {a.labels.replace(',', ' / ')}.", False),
        ("3. Kasus ragu: pilih satu label, tulis nomor aturan atau alasan singkat di kolom catatan (opsional).", False),
        ("4. Jangan mengubah kolom no, id_ulasan, teks_ulasan. Isi sendiri-sendiri, tanpa berdiskusi dan tanpa melihat jawaban anotator lain.", False),
        ("5. Jangan melihat label lexicon saat mengerjakan.", False), ("", False),
        ("Definisi singkat (rincian lengkap di pedoman_anotasi.md v1.1)", True),
        ("positif: pengguna puas, terbantu, atau memuji APLIKASI Mobile JKN.", False),
        ("negatif: pengguna kecewa, kesulitan, atau mengeluh tentang APLIKASI.", False),
        ("X: tidak ada polaritas yang bisa dinilai (pertanyaan murni, spam, tidak bermakna, tidak menyangkut aplikasi). Tidak ada kelas netral.", False),
        ("Aturan baru v1.1: pujian, doa, atau terima kasih tanpa menyebut aplikasi/fitur = X (aturan 14); pujian kepada petugas/layanan, bukan aplikasi = X (aturan 15).", False),
        ("", False),
        ("Contoh pengisian (ilustrasi, bukan data)", True),
        ("   'aplikasi tidak bisa dibuka'  ->  negatif  |  'Terima kasih, semoga sehat selalu'  ->  X (aturan 14)", False), ("", False),
        (f"Jumlah baris: {len(d)}", False)]
    for i, (t, b) in enumerate(baris, 1):
        c = ws0.cell(row=i, column=1, value=t); c.font = Font(name=F, bold=b, size=12 if i == 1 else 11)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws0.column_dimensions["A"].width = 110
    ws = wb.create_sheet("Anotasi")
    for j, h in enumerate(["no", "id_ulasan", "teks_ulasan", "label_manual", "catatan"], 1):
        c = ws.cell(row=1, column=j, value=h); c.font = Font(name=F, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", start_color="305496"); c.alignment = Alignment(horizontal="center"); c.border = bd
    kuning = PatternFill("solid", start_color="FFF2CC")
    for i, r in enumerate(d.itertuples(index=False), 2):
        for j, v in enumerate([i - 1, r.id_ulasan, r.teks_ulasan, None, None], 1):
            c = ws.cell(row=i, column=j, value=v); c.font = Font(name=F); c.border = bd
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if j >= 4: c.fill = kuning
    last = len(d) + 1
    dv = DataValidation(type="list", formula1=f'"{a.labels}"', allow_blank=True, showErrorMessage=True,
                        errorTitle="Label tidak valid", error=f"Pilih salah satu: {a.labels}")
    ws.add_data_validation(dv); dv.add(f"D2:D{last}")
    for col, w in zip("ABCDEFGH", [6, 11, 90, 15, 35, 3, 10, 10]): ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"; ws.auto_filter.ref = f"A1:E{last}"
    ws["G1"] = "Progres"; ws["G2"] = "Terisi"; ws["H2"] = f"=COUNTA(D2:D{last})"
    ws["G3"] = "Total"; ws["H3"] = f"=COUNTA(A2:A{last})"; ws["G4"] = "Persen"
    ws["H4"] = "=IF(H3=0,0,H2/H3)"; ws["H4"].number_format = "0%"
    for c in ("G1", "G2", "G3", "G4", "H2", "H3", "H4"): ws[c].font = Font(name=F, bold=(c == "G1"))
    wb.save(out / f"anotasi_{nama}.xlsx")

for n in ["najwa", "zaqia"]: tulis(n)
print(master.penugasan.value_counts().to_string())
print("Total unik:", len(master), "| baris korpus terwakili:", len(peta))
