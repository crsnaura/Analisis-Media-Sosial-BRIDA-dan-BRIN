"""Ekspor seluruh hasil ke satu workbook Excel (menggantikan file xlsx statis versi 1)."""
from __future__ import annotations

from io import BytesIO

import pandas as pd


def _safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if str(out[c].dtype).startswith("datetime64") and getattr(out[c].dt, "tz", None) is not None:
            out[c] = out[c].dt.tz_localize(None)
    return out


def build_workbook(d: pd.DataFrame, core: dict, models: dict | None = None, action: pd.DataFrame | None = None) -> bytes:
    sheets = {
        "Ringkasan akun": core["account_summary"],
        "Gate kualitas": core["quality"]["gates"],
        "Likes per format": core["quality"]["missing_by_format"],
        "Median + CI95": core["summary_format"],
        "Uji format": core["format_effect"],
        "Uji hilang likes": core["missingness"],
        "Korelasi fitur": core["correlations"],
        "Temuan": core["findings"],
        "Prioritas masalah": core["priority"],
    }
    t = core["topics"]
    if t.get("ok"):
        sheets["Topik"] = t["topics"]
        sheets["Sweep k"] = t["sweep"]
        sheets["NMF vs LDA"] = t["compare"]
    sheets["Kata engagement"] = core["log_odds"]
    if models:
        sheets["Model CV"] = models["cv_summary"]
        sheets["Model holdout"] = models["holdout"]
        sheets["Importance"] = models["importance"]
        sheets["Ablasi"] = models["ablation"]
    if action is not None:
        sheets["Rekomendasi"] = action
    cols = ["akun", "tanggal", "format", "caption_asli", "jumlah_kata", "jumlah_hashtag", "likes", "komentar", "views",
            "interaksi_tercatat", "rei", "engagement_tinggi", "url_post"]
    sheets["Data bersih"] = d[[c for c in cols if c in d.columns]]
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            _safe(df).to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()
