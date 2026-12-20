"""Penanggung jawab: B
Pelabelan sentimen dengan lexicon InSet dan perbandingannya dengan label emas.

Berkas InSet (unduh dari github.com/fajri91/InSet) diletakkan di:
    resources/positive.tsv   (kolom: word, weight)
    resources/negative.tsv   (kolom: word, weight)
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix)


# ------------------------------------------------------------------ InSet
def muat_inset(resources_dir):
    """Membaca positive.tsv dan negative.tsv menjadi dict {kata: bobot}."""
    res = Path(resources_dir)
    kamus = {}
    for nama in ("positive.tsv", "negative.tsv"):
        path = res / nama
        if not path.exists():
            raise FileNotFoundError(f"Berkas InSet tidak ditemukan: {path}")
        df = pd.read_csv(path, sep="\t")
        df.columns = [c.strip().lower() for c in df.columns]
        kata, bobot = df.columns[0], df.columns[1]
        for w, b in zip(df[kata].astype(str).str.lower(), df[bobot]):
            kamus[w] = float(b)
    return kamus


def skor_lexicon(teks, kamus):
    """Jumlah bobot semua kata pada teks yang ada di kamus."""
    if not isinstance(teks, str):
        return 0.0
    return sum(kamus.get(t, 0.0) for t in teks.split())


def label_dari_skor(skor):
    """skor > 0 positif, skor < 0 negatif, skor = 0 tidak terklasifikasi."""
    if skor > 0:
        return "positif"
    if skor < 0:
        return "negatif"
    return "tidak_terklasifikasi"


def label_lexicon(df, kamus, kolom="teks_sentimen"):
    """Menambah kolom skor_lexicon dan label_lexicon pada df."""
    out = df.copy()
    out["skor_lexicon"] = out[kolom].apply(lambda t: skor_lexicon(t, kamus))
    out["label_lexicon"] = out["skor_lexicon"].apply(label_dari_skor)
    return out


# ------------------------------------------------------- label emas + Kappa
def muat_label_emas(path, sep=";"):
    """Membaca label_emas_300.csv, membuang ulasan berlabel X."""
    g = pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype={"id_ulasan": int})
    g = g[g["label_emas"].isin(["positif", "negatif"])].copy()
    return g[["id_ulasan", "label_emas"]]


def hitung_kappa(a, b):
    return cohen_kappa_score(a, b)


def bandingkan(df_lex, label_emas):
    """Membandingkan label lexicon dengan label emas.

    Mengembalikan dict berisi:
      n_emas, cakupan, akurasi_terklasifikasi, akurasi_semua, kappa_terklasifikasi, df
    - akurasi_terklasifikasi : hanya ulasan yang lexicon-nya berani menilai (skor != 0)
    - akurasi_semua          : ulasan skor 0 dihitung salah (lebih ketat)
    """
    m = label_emas.merge(df_lex[["id_ulasan", "teks_sentimen", "skor_lexicon", "label_lexicon"]],
                         on="id_ulasan", how="left")
    ada = m["label_lexicon"].isin(["positif", "negatif"])
    hasil = {
        "n_emas": len(m),
        "n_terklasifikasi": int(ada.sum()),
        "cakupan": ada.mean(),
        "akurasi_semua": (m["label_lexicon"] == m["label_emas"]).mean(),
        "df": m,
    }
    if ada.any():
        t = m[ada]
        hasil["akurasi_terklasifikasi"] = accuracy_score(t["label_emas"], t["label_lexicon"])
        hasil["kappa_terklasifikasi"] = hitung_kappa(t["label_emas"], t["label_lexicon"])
        hasil["matriks"] = confusion_matrix(t["label_emas"], t["label_lexicon"],
                                            labels=["positif", "negatif"])
        hasil["laporan"] = classification_report(t["label_emas"], t["label_lexicon"],
                                                 labels=["positif", "negatif"], zero_division=0)
    return hasil
