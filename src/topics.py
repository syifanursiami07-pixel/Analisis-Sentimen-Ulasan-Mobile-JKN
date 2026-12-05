"""Penanggung jawab: C
Fungsi yang direncanakan: latih_lda(), latih_nmf(), hitung_coherence()
"""
"""Penanggung jawab: Pemodelan Topik (LDA & NMF)
Pemetaan topik keluhan dan aspirasi ulasan Mobile JKN menggunakan LDA dan NMF.

Kolom input utama dari Preprocessor:
- teks_topik : teks yang sudah melalui pembersihan, normalisasi slang,
                 penghapusan stopword/domain, dan stemming
"""

from pathlib import Path
import time

from gensim.corpora import Dictionary
from gensim.models.coherencemodel import CoherenceModel
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def ambil_top_kata_topik(model, daftar_fitur, top_n=10):
    """Mengembalikan list of dict berisi kata kunci utama tiap topik."""
    if len(daftar_fitur) == 0:
        return []

    n_kata = min(top_n, len(daftar_fitur))
    hasil = []
    for idx_topik, bobot_kata in enumerate(model.components_):
        indeks_teratas = bobot_kata.argsort()[::-1][:n_kata]
        kata_kunci = [daftar_fitur[i] for i in indeks_teratas]
        skor_kata = [float(bobot_kata[i]) for i in indeks_teratas]
        hasil.append({
            "topik_id": idx_topik + 1,
            "kata_kunci": kata_kunci,
            "teks_kata_kunci": ", ".join(kata_kunci),
            "skor_kata": skor_kata,
        })
    return hasil


# ----------------------------------------------------------------------- LDA
def latih_lda(
    teks_series,
    n_topics=5,
    top_n=10,
    max_df=0.95,
    min_df=5,
    ngram_range=(1, 1),
    max_iter=15,
    learning_method="online",
    random_state=42,
    verbose=True,
):
    """Melatih model LDA menggunakan CountVectorizer dan mengembalikan artefak."""
    t0 = time.perf_counter()
    korpus = teks_series.fillna("").astype(str).tolist()
    vectorizer = CountVectorizer(
        max_df=max_df,
        min_df=min_df,
        ngram_range=ngram_range,
    )
    X_counts = vectorizer.fit_transform(korpus)
    fitur = vectorizer.get_feature_names_out()

    if X_counts.shape[1] == 0:
        raise ValueError(
            "Kosakata CountVectorizer kosong. Coba turunkan nilai min_df atau periksa teks_topik."
        )

    model = LatentDirichletAllocation(
        n_components=n_topics,
        max_iter=max_iter,
        learning_method=learning_method,
        random_state=random_state,
    )
    distribusi_dokumen = model.fit_transform(X_counts)

    if verbose:
        print(
            f"[LDA] Selesai dalam {time.perf_counter() - t0:.2f}s | "
            f"shape={X_counts.shape} | n_topics={n_topics}"
        )

    return {
        "model": model,
        "vectorizer": vectorizer,
        "X": X_counts,
        "fitur": fitur,
        "distribusi_dokumen": distribusi_dokumen,
        "ringkasan_topik": ambil_top_kata_topik(model, fitur, top_n=top_n),
    }


# ----------------------------------------------------------------------- NMF
def latih_nmf(
    teks_series,
    n_topics=5,
    top_n=10,
    max_df=0.95,
    min_df=5,
    ngram_range=(1, 1),
    max_iter=200,
    tol=1e-3,
    random_state=42,
    verbose=True,
):
    """Melatih model NMF menggunakan TfidfVectorizer dan mengembalikan artefak."""
    t0 = time.perf_counter()
    korpus = teks_series.fillna("").astype(str).tolist()
    vectorizer = TfidfVectorizer(
        max_df=max_df,
        min_df=min_df,
        ngram_range=ngram_range,
    )
    X_tfidf = vectorizer.fit_transform(korpus)
    fitur = vectorizer.get_feature_names_out()

    if X_tfidf.shape[1] == 0:
        raise ValueError(
            "Kosakata TfidfVectorizer kosong. Coba turunkan nilai min_df atau periksa teks_topik."
        )

    model = NMF(
        n_components=n_topics,
        init="nndsvd",
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )
    distribusi_dokumen = model.fit_transform(X_tfidf)

    if verbose:
        print(
            f"[NMF] Selesai dalam {time.perf_counter() - t0:.2f}s | "
            f"shape={X_tfidf.shape} | n_topics={n_topics} | iter={model.n_iter_}"
        )

    return {
        "model": model,
        "vectorizer": vectorizer,
        "X": X_tfidf,
        "fitur": fitur,
        "distribusi_dokumen": distribusi_dokumen,
        "ringkasan_topik": ambil_top_kata_topik(model, fitur, top_n=top_n),
    }


# ---------------------------------------------------------------- Coherence
def hitung_coherence(
    teks_series,
    ringkasan_topik=None,
    model=None,
    daftar_fitur=None,
    top_n=10,
    coherence="c_v",
    processes=1,
):
    """Menghitung skor coherence topik menggunakan gensim CoherenceModel.

    Bisa menerima `ringkasan_topik` (dari `hasil_lda`/`hasil_nmf`) atau
    kombinasi `(model, daftar_fitur)`.
    """
    teks_bersih = teks_series.fillna("").astype(str).tolist()
    token_dokumen = [t.split() for t in teks_bersih if t.strip()]
    if not token_dokumen:
        raise ValueError("Korpus token kosong untuk menghitung coherence.")

    if ringkasan_topik is not None:
        topik_kata = [
            item["kata_kunci"][:top_n]
            for item in ringkasan_topik
            if item.get("kata_kunci")
        ]
    elif model is not None and daftar_fitur is not None:
        ringkasan_tmp = ambil_top_kata_topik(model, daftar_fitur, top_n=top_n)
        topik_kata = [item["kata_kunci"] for item in ringkasan_tmp]
    else:
        raise ValueError(
            "Berikan `ringkasan_topik` atau pasangan `(model, daftar_fitur)`."
        )

    if not topik_kata:
        raise ValueError("Daftar kata kunci topik kosong.")

    dictionary = Dictionary(token_dokumen)
    corpus_bow = [dictionary.doc2bow(dok) for dok in token_dokumen]

    cm = CoherenceModel(
        topics=topik_kata,
        texts=token_dokumen,
        corpus=corpus_bow,
        dictionary=dictionary,
        coherence=coherence,
        processes=processes,
    )
    return float(cm.get_coherence())


# ------------------------------------------------------ Penetapan ke DataFrame
def tetapkan_topik_df(df, distribusi_dokumen, prefix="lda"):
    """Menambahkan kolom topik dominan dan skor tertingginya ke salinan df."""
    out = df.copy()
    indeks_dominan = np.asarray(distribusi_dokumen).argmax(axis=1)
    out[f"topik_{prefix}"] = indeks_dominan + 1
    out[f"skor_topik_{prefix}"] = np.asarray(distribusi_dokumen).max(axis=1)
    return out


def simpan_ringkasan_topik(ringkasan_topik, path_csv):
    """Menyimpan daftar topik dan kata kuncinya ke file CSV."""
    out_path = Path(path_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "topik_id": item["topik_id"],
            "kata_kunci": item["teks_kata_kunci"],
        }
        for item in ringkasan_topik
    ]
    pd.DataFrame(rows).to_csv(out_path, index=False)
    return out_path

# output LDA
import pandas as pd

# Pastikan df sudah ada; jika belum, muat dan jalankan Preprocessor
if "df" not in globals() or "teks_topik" not in df.columns:
    df = pd.read_csv("anotasi_300_anatator1.csv")
    prep = Preprocessor(resources_dir="resources")
    df = prep.proses_df(df, kolom="teks_ulasan")

# Latih LDA dan tetapkan topik dominan ke DataFrame
hasil_lda = latih_lda(df["teks_topik"], n_topics=5, top_n=10, min_df=2)
df_lda = tetapkan_topik_df(df, hasil_lda["distribusi_dokumen"], prefix="lda")

# Hitung coherence LDA
coherence_lda = hitung_coherence(
    df["teks_topik"],
    ringkasan_topik=hasil_lda["ringkasan_topik"],
    top_n=10,
    coherence="c_v",
    processes=1,
)

# Petakan nomor topik dominan (1..5) ke teks_kata_kunci hasil LDA
peta_kata_lda = {
    item["topik_id"]: item["teks_kata_kunci"]
    for item in hasil_lda["ringkasan_topik"]
}
df_lda["teks_kata_kunci"] = df_lda["topik_lda"].map(peta_kata_lda)

print("Shape distribusi LDA:", hasil_lda["distribusi_dokumen"].shape)
print(f"Coherence LDA (c_v): {coherence_lda:.4f}")

pd.set_option("display.max_rows", 50)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
pd.set_option("display.max_colwidth", 65)

kolom_lda = [
    c for c in ["id_ulasan", "teks_kata_kunci", "topik_lda", "skor_topik_lda"]
    if c in df_lda.columns
]
print(df_lda[kolom_lda].head(20).to_string())


# output NMF
import pandas as pd

# Pastikan df sudah ada; jika belum, muat dan jalankan Preprocessor
if "df" not in globals() or "teks_topik" not in df.columns:
    df = pd.read_csv("anotasi_300_anatator1.csv")
    prep = Preprocessor(resources_dir="resources")
    df = prep.proses_df(df, kolom="teks_ulasan")

# Latih NMF dan tetapkan topik dominan ke DataFrame
hasil_nmf = latih_nmf(df["teks_topik"], n_topics=5, top_n=10, min_df=2)
df_nmf = tetapkan_topik_df(df, hasil_nmf["distribusi_dokumen"], prefix="nmf")

# Hitung coherence NMF
coherence_nmf = hitung_coherence(
    df["teks_topik"],
    ringkasan_topik=hasil_nmf["ringkasan_topik"],
    top_n=10,
    coherence="c_v",
    processes=1,
)

# Petakan nomor topik dominan (1..5) ke teks_kata_kunci hasil NMF
peta_kata_nmf = {
    item["topik_id"]: item["teks_kata_kunci"]
    for item in hasil_nmf["ringkasan_topik"]
}
df_nmf["teks_kata_kunci"] = df_nmf["topik_nmf"].map(peta_kata_nmf)

print("Shape distribusi NMF:", hasil_nmf["distribusi_dokumen"].shape)
print(f"Coherence NMF (c_v): {coherence_nmf:.4f}")

pd.set_option("display.max_rows", 50)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)
pd.set_option("display.max_colwidth", 65)

kolom_nmf = [
    c for c in ["id_ulasan", "teks_kata_kunci", "topik_nmf", "skor_topik_nmf"]
    if c in df_nmf.columns
]
print(df_nmf[kolom_nmf].head(20).to_string())
