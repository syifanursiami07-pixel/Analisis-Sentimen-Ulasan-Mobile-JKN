"""Penanggung jawab: A
Fungsi yang direncanakan: bersihkan_teks(), buat_teks_sentimen(), buat_teks_topik()
"""
"""
Preprocessing ulasan Mobile JKN.

Menghasilkan dua versi teks:
  - teks_sentimen : stopword dibuang, NEGASI DIPERTAHANKAN (untuk klasifikasi sentimen)
  - teks_topik    : stopword + negasi + stopword domain dibuang (untuk pemodelan topik)

Urutan tahap:
  cleaning -> case folding -> normalisasi slang -> tokenisasi
  -> stopword removal -> stemming (Sastrawi) -> penyaringan akhir
"""
import re
from pathlib import Path

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ---------------------------------------------------------------- kata khusus
# Negasi: dipertahankan di versi sentimen, dibuang di versi topik.
NEGASI = {"tidak", "bukan", "belum", "jangan", "tanpa", "tak"}

# Kata penentu polaritas / intensitas yang TIDAK boleh ikut terbuang sebagai
# stopword pada versi sentimen (mis. "kurang bagus", "bagus sekali", "bagus tapi lemot").
PENENTU_SENTIMEN = {
    "kurang", "sangat", "sekali", "terlalu", "paling", "lebih", "cukup",
    "tapi", "tetapi", "namun", "hanya", "masih", "bisa",
}

# Kata yang sering salah di-stem oleh Sastrawi (bukan->buka, terlalu->lalu, sekali->kali).
# Token di himpunan ini TIDAK di-stem.
DILINDUNGI = NEGASI | PENENTU_SENTIMEN | {
    "bpjs", "jkn", "faskes", "otp", "kis", "nik", "login", "mobile",
}

# Stopword domain default (untuk topik). Bisa ditambah lewat resources/stopword_domain.txt
STOPWORD_DOMAIN_DEFAULT = {
    "aplikasi", "app", "mobile", "jkn", "bpjs", "kesehatan", "tolong", "mohon",
    "bagus", "mantap", "ok", "oke", "terima", "kasih", "makasih", "thanks",
}

# Kamus slang default. Isi lengkap sebaiknya di resources/kamus_slang.csv
# (kolom: slang,formal). File CSV akan menimpa/menambah entri ini.
SLANG_DEFAULT = {
    # negasi
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak", "gk": "tidak", "tdk": "tidak",
    "gabisa": "tidak bisa", "gbs": "tidak bisa", "gaada": "tidak ada",
    "blm": "belum", "blum": "belum",
    # umum
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "untk": "untuk",
    "krn": "karena", "karna": "karena", "udh": "sudah", "udah": "sudah",
    "sdh": "sudah", "tp": "tapi", "jd": "jadi", "jg": "juga", "sy": "saya",
    "aq": "aku", "dr": "dari", "dlm": "dalam", "pd": "pada", "trs": "terus",
    "lg": "lagi", "sm": "sama", "bs": "bisa", "bgt": "sangat", "banget": "sangat",
    "bngt": "sangat", "kyk": "seperti", "kayak": "seperti", "spt": "seperti",
    "org": "orang", "cmn": "cuma", "emg": "memang", "males": "malas",
    "tlg": "tolong", "pake": "pakai", "pakek": "pakai", "skrg": "sekarang",
    "sampe": "sampai", "bkn": "bukan", "knp": "kenapa", "gmn": "bagaimana",
    "gimana": "bagaimana", "kok": "kok", "dpt": "dapat", "hrs": "harus",
    "lbh": "lebih", "mksh": "terima kasih", "makasih": "terima kasih",
    "thx": "terima kasih", "thanks": "terima kasih", "bagu": "bagus",
    # istilah teknis
    "ngelag": "lag", "lemot": "lambat", "eror": "error", "erorr": "error",
    "nge-lag": "lag", "apk": "aplikasi", "app": "aplikasi", "aplikasinya": "aplikasi",
}

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_MENTION = re.compile(r"[@#]\w+")
_NON_HURUF = re.compile(r"[^a-z\s]")
_ULANG = re.compile(r"(.)\1{2,}")       # "bagusss" -> "bagus"
_SPASI = re.compile(r"\s+")


# ---------------------------------------------------------------- duplikat
def hapus_kosong_duplikat(df, kolom="teks_clean"):
    """Buang ulasan kosong dan duplikat (proposal BAB 2E, Langkah 2).
    Duplikat = teks pada `kolom` sama persis; kemunculan pertama dipertahankan.
    """
    n0 = len(df)
    df = df[df[kolom].fillna("").str.strip() != ""]
    n1 = len(df)
    df = df.drop_duplicates(kolom, keep="first")
    print(f"awal {n0} | tanpa kosong {n1} | tanpa duplikat {len(df)} | dibuang {n1 - len(df)}")
    return df

# ---------------------------------------------------------------- resource
def _baca_slang(path):
    kamus = dict(SLANG_DEFAULT)
    if path and Path(path).exists():
        df = pd.read_csv(path)
        kamus.update(dict(zip(df["slang"].str.lower(), df["formal"].str.lower())))
    return kamus


def _baca_daftar(path):
    if path and Path(path).exists():
        return {w.strip().lower() for w in Path(path).read_text(encoding="utf-8").splitlines() if w.strip()}
    return set()


class Preprocessor:
    def __init__(self, resources_dir=None):
        res = Path(resources_dir) if resources_dir else None
        self.slang = _baca_slang(res / "kamus_slang.csv" if res else None)
        self.stop_dasar = set(StopWordRemoverFactory().get_stop_words())
        self.stop_domain = STOPWORD_DOMAIN_DEFAULT | _baca_daftar(res / "stopword_domain.txt" if res else None)
        self.dilindungi = DILINDUNGI | _baca_daftar(res / "kamus_istilah_jkn.txt" if res else None)

        # Versi sentimen: stopword dasar dikurangi negasi dan penentu polaritas.
        self.stop_sentimen = self.stop_dasar - NEGASI - PENENTU_SENTIMEN
        # Versi topik: stopword dasar + negasi + penentu + domain.
        self.stop_topik = self.stop_dasar | NEGASI | PENENTU_SENTIMEN | self.stop_domain

        self._stemmer = StemmerFactory().create_stemmer()
        self._cache = {}

    # ------------------------------------------------------------ tahap-tahap
    @staticmethod
    def cleaning_casefolding(teks):
        """Cleaning + case folding."""
        t = str(teks).lower()
        t = _URL.sub(" ", t)
        t = _MENTION.sub(" ", t)
        t = _NON_HURUF.sub(" ", t)      # buang angka, tanda baca, emoji
        t = _ULANG.sub(r"\1", t)
        return _SPASI.sub(" ", t).strip()

    def normalisasi(self, teks):
        """Normalisasi slang -> kata baku. Hasil tetap berupa string."""
        out = []
        for tok in teks.split():
            out.extend(self.slang.get(tok, tok).split())
        return " ".join(out)

    @staticmethod
    def tokenisasi(teks):
        return teks.split()

    def stem(self, tok):
        if tok in self.dilindungi:
            return tok
        if tok not in self._cache:
            self._cache[tok] = self._stemmer.stem(tok)
        return self._cache[tok]

    # ------------------------------------------------------------ pipeline
    def proses(self, teks):
        """Mengembalikan dict berisi hasil tiap tahap."""
        clean = self.cleaning_casefolding(teks)
        norm = self.normalisasi(clean)
        tokens = self.tokenisasi(norm)

        # --- versi sentimen (negasi dipertahankan)
        tok_s = [t for t in tokens if t not in self.stop_sentimen]
        tok_s = [self.stem(t) for t in tok_s]
        tok_s = [t for t in tok_s if len(t) > 1]

        # --- versi topik (negasi + stopword domain dibuang)
        tok_t = [t for t in tokens if t not in self.stop_topik]
        tok_t = [self.stem(t) for t in tok_t]
        tok_t = [t for t in tok_t if len(t) > 2 and t not in self.stop_topik]

        return {
            "teks_clean": clean,
            "teks_norm": norm,
            "teks_sentimen": " ".join(tok_s),
            "teks_topik": " ".join(tok_t),
        }

    def proses_df(self, df, kolom="teks_ulasan"):
        hasil = pd.DataFrame([self.proses(t) for t in df[kolom]], index=df.index)
        return pd.concat([df, hasil], axis=1)