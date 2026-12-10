from pathlib import Path
import random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "mobile_jkn_ulasan_mentah.csv"
CLEAN = ROOT / "data" / "interim" / "ulasan_bersih.csv"
LABEL_FINAL = ROOT / "data" / "labels" / "label_final.csv"
TOPIK = ROOT / "data" / "results" / "topik_per_ulasan.csv"
PREDIKSI = ROOT / "data" / "results" / "prediksi_sentimen.csv"
RESOURCES = ROOT / "resources"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
