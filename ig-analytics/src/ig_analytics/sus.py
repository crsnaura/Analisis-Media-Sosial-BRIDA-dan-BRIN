"""System Usability Scale (SUS) untuk evaluasi pengguna (UAT). 10 butir, skala 1-5."""
from __future__ import annotations

import numpy as np
import pandas as pd

SUS_ITEMS = [
    "Saya rasa saya akan sering menggunakan sistem ini.",
    "Saya merasa sistem ini terlalu rumit padahal seharusnya bisa sederhana.",
    "Saya merasa sistem ini mudah digunakan.",
    "Saya membutuhkan bantuan orang teknis untuk dapat menggunakan sistem ini.",
    "Saya merasa fungsi-fungsi dalam sistem ini terintegrasi dengan baik.",
    "Saya merasa ada terlalu banyak inkonsistensi pada sistem ini.",
    "Saya rasa kebanyakan orang akan cepat belajar menggunakan sistem ini.",
    "Saya merasa sistem ini sangat membingungkan.",
    "Saya merasa sangat percaya diri menggunakan sistem ini.",
    "Saya perlu belajar banyak hal sebelum dapat menggunakan sistem ini.",
]
COLS = [f"Q{i}" for i in range(1, 11)]


def score_row(values) -> float:
    v = np.asarray(values, dtype=float)
    if v.shape != (10,) or np.any((v < 1) | (v > 5)) or np.any(np.isnan(v)):
        raise ValueError("Setiap responden harus punya 10 jawaban bernilai 1-5.")
    odd = v[0::2] - 1          # butir 1,3,5,7,9 (positif)
    even = 5 - v[1::2]         # butir 2,4,6,8,10 (negatif)
    return float((odd.sum() + even.sum()) * 2.5)


def grade(score: float) -> str:
    return ("Sangat baik (>80,3)" if score > 80.3 else "Baik (68–80,3)" if score >= 68
            else "Marginal (51–68)" if score >= 51 else "Buruk (<51)")


def score_frame(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom SUS hilang: {missing}")
    out = df.copy()
    out["Skor SUS"] = [score_row(r) for r in out[COLS].to_numpy()]
    out["Kategori"] = out["Skor SUS"].map(grade)
    return out


def template() -> pd.DataFrame:
    return pd.DataFrame([[4, 2, 4, 2, 4, 2, 4, 2, 4, 2]], columns=COLS).assign(Responden="R1")
