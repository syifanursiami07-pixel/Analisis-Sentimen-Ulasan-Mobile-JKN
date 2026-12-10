"""Membuat data/labels/label_final.csv (Penanggung jawab: B).

Jalankan dari root proyek:  python scripts/bikin_label_final.py

Aturan:
1. Label utama = label manual (label emas hasil dua anotator + diskusi). Ulasan X tidak dimasukkan.
2. Label disalin ke ulasan lain yang teks_norm-nya sama (kunci = teks_norm huruf kecil).
   Jika kelompok punya label berbeda-beda, kelompok dibuang dan dilaporkan.
3. split dibuat per KELOMPOK teks_norm yang sama (tidak ada teks kembar di latih dan uji),
   stratified menurut label, 80/20, seed 42.
4. label_lexicon diisi dari InSet (kosong bila skor 0). label_final = label_manual.
Kolom sesuai docs/kontrak_data.md: id_ulasan, label_lexicon, label_manual, label_final, split
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import CLEAN, LABEL_FINAL, RESOURCES, SEED
from src.labeling import muat_inset, label_lexicon

EMAS = ROOT / "data" / "labels" / "label_emas_gabungan.csv"
MASTER = ROOT / "data" / "labels" / "arsip" / "sampel_master.csv"   # teks_norm 700 ulasan tambahan

bersih = pd.read_csv(CLEAN)
bersih["kunci"] = bersih["teks_norm"].fillna("").str.strip().str.lower()

emas = pd.read_csv(EMAS, sep=None, engine="python", encoding="utf-8-sig")
emas = emas[["id_ulasan", "label_emas"]]
emas = emas.merge(bersih[["id_ulasan", "kunci"]], on="id_ulasan", how="left")
print("label emas:", len(emas), "| id tidak ada di data bersih:", emas["kunci"].isna().sum())

# Sampel tambahan diambil dari korpus sebelum duplikat dibuang, sehingga sebagian id-nya tidak ada
# di ulasan_bersih.csv. Untuk id itu kuncinya diambil dari teks_norm di sampel_master.csv.
master = pd.read_csv(MASTER)
master["kunci"] = master["teks_norm"].fillna("").str.strip().str.lower()
pulih = emas["id_ulasan"].map(master.set_index("id_ulasan")["kunci"])
emas["kunci"] = emas["kunci"].fillna(pulih)
ada = emas["kunci"].isin(set(bersih["kunci"]))
print("kunci tanpa baris di data bersih (label tidak terpakai):", int((~ada).sum()))
emas = emas[ada]

# 1. satu label per kunci; kelompok yang labelnya bertentangan dibuang
per_kunci = emas.groupby("kunci")["label_emas"].agg(lambda s: set(s))
bentrok = per_kunci[per_kunci.apply(len) > 1].index
print("kelompok teks dengan label bertentangan (dibuang):", len(bentrok))
per_kunci = per_kunci.drop(bentrok).apply(lambda s: next(iter(s)))

# 2. salin ke semua ulasan dengan teks_norm sama; X dibuang
out = bersih.merge(per_kunci.rename("label_manual"), left_on="kunci", right_index=True, how="inner")
n_x = (out["label_manual"] == "X").sum()
out = out[out["label_manual"].isin(["positif", "negatif"])].copy()
print(f"ulasan berlabel setelah disalin ke teks kembar: {len(out)} (X dibuang: {n_x})")

# 3. split per kelompok
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
tr, te = next(sgkf.split(out, out["label_manual"], groups=out["kunci"]))
out["split"] = "train"
out.iloc[te, out.columns.get_loc("split")] = "test"

# 4. label lexicon
kamus = muat_inset(RESOURCES)
lex = label_lexicon(bersih, kamus)[["id_ulasan", "label_lexicon"]]
lex["label_lexicon"] = lex["label_lexicon"].replace("tidak_terklasifikasi", pd.NA)
out = out.merge(lex, on="id_ulasan", how="left")
out["label_final"] = out["label_manual"]

hasil = out[["id_ulasan", "label_lexicon", "label_manual", "label_final", "split"]].sort_values("id_ulasan")
LABEL_FINAL.parent.mkdir(parents=True, exist_ok=True)
hasil.to_csv(LABEL_FINAL, index=False)

print("\nDisimpan:", LABEL_FINAL, hasil.shape)
print(hasil["label_final"].value_counts().to_string())
print(hasil["split"].value_counts().to_string())
print(pd.crosstab(hasil["split"], hasil["label_final"], normalize="index").round(3).to_string())
