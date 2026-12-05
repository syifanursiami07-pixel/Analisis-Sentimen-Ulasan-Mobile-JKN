"""Penanggung jawab: C (Feature Engineering)
Ekstraksi fitur teks menggunakan TF-IDF dan FastText dari hasil preprocessing.

Kolom input standar dari Preprocessor:
  - teks_sentimen : untuk kebutuhan klasifikasi sentimen
  - teks_topik    : untuk kebutuhan pemodelan topik
"""

from pathlib import Path

from gensim.models import FastText
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


# -------------------------------------------------------------------- TF-IDF
def bangun_tfidf(
    teks_series,
    max_df=0.95,
    min_df=2,
    ngram_range=(1, 2),
):
    """Membentuk vectorizer dan matriks TF-IDF dari Series teks."""
    korpus = teks_series.fillna("").astype(str).tolist()
    vectorizer = TfidfVectorizer(
        max_df=max_df,
        min_df=min_df,
        ngram_range=ngram_range,
    )
    matriks_tfidf = vectorizer.fit_transform(korpus)
    return vectorizer, matriks_tfidf


# ------------------------------------------------------------------ FastText
def tokenisasi_korpus(teks_series):
    """Mengubah Series teks menjadi list of list token string."""
    return [str(t).split() for t in teks_series.fillna("")]


def latih_fasttext(
    teks_series,
    vector_size=100,
    window=5,
    min_count=2,
    sg=1,
    epochs=10,
    workers=4,
    seed=42,
):
    """Melatih model FastText dari korpus teks yang sudah diproses."""
    kalimat = tokenisasi_korpus(teks_series)
    model = FastText(
        sentences=kalimat,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        workers=workers,
        seed=seed,
    )
    return model


def vektor_dokumen_fasttext(tokens, model, vector_size=None):
    """Menghitung vektor rata-rata satu dokumen dari embedding FastText."""
    dim = vector_size or model.vector_size
    if not tokens:
        return np.zeros(dim, dtype=np.float32)

    vektor_valid = [model.wv[tok] for tok in tokens if tok in model.wv]
    if not vektor_valid:
        return np.zeros(dim, dtype=np.float32)

    return np.mean(vektor_valid, axis=0).astype(np.float32)


def bangun_fitur_fasttext(
    teks_series,
    vector_size=100,
    window=5,
    min_count=2,
    sg=1,
    epochs=10,
    workers=4,
    seed=42,
):
    """Melatih FastText lalu mengembalikan (model, matriks_fitur_2d)."""
    model = latih_fasttext(
        teks_series=teks_series,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        epochs=epochs,
        workers=workers,
        seed=seed,
    )
    korpus_token = tokenisasi_korpus(teks_series)
    matriks_ft = np.vstack([
        vektor_dokumen_fasttext(toks, model, model.vector_size)
        for toks in korpus_token
    ])
    return model, matriks_ft


def simpan_model_fasttext(model, path_model):
    """Menyimpan model FastText ke lokasi yang ditentukan."""
    out_path = Path(path_model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out_path))
    return out_path
