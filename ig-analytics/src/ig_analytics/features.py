"""Rekayasa fitur + metrik engagement relatif (agar akun berskala beda bisa dibandingkan)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config as C

_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\U0001F000-\U0001F2FF]")
_HASHTAG = re.compile(r"(?<!\w)#(\w+)")
_MENTION = re.compile(r"(?<!\w)@([\w.]+)")


def hashtags(text: str) -> list[str]:
    return _HASHTAG.findall(text.lower()) if isinstance(text, str) else []


def clean_caption(text) -> str:
    s = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text).lower()
    s = re.sub(r"https?://\S+|www\.\S+", " ", s)
    s = re.sub(r"@[\w.]+", " ", s)
    s = re.sub(r"#(\w+)", r" \1 ", s)
    s = _EMOJI.sub(" ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def robust_z(x: pd.Series) -> pd.Series:
    """z-score robust (median & MAD). Fallback ke std bila MAD = 0."""
    x = x.astype(float)
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    if not np.isfinite(mad) or mad == 0:
        mad = x.std(ddof=0)
    if not np.isfinite(mad) or mad == 0:
        return pd.Series(np.where(x.notna(), 0.0, np.nan), index=x.index)
    return (x - med) / mad


def add_engagement(d: pd.DataFrame) -> pd.DataFrame:
    """Relative Engagement Index (REI): z-score robust dari log1p(interaksi) DI DALAM tiap akun.
    Alasan: interaksi BRIN ~30x akun BRIDA; membandingkan angka mentah = membandingkan ukuran akun,
    bukan kualitas konten. REI > 0 berarti di atas median akunnya sendiri."""
    d = d.copy()
    d["log_interaksi"] = np.log1p(d["interaksi_tercatat"])
    d["rei"] = d.groupby("akun")["log_interaksi"].transform(robust_z)
    d["persentil_akun"] = d.groupby("akun")["interaksi_tercatat"].rank(pct=True)
    d["engagement_tinggi"] = np.where(d["rei"].notna(), (d["rei"] > 0).astype(float), np.nan)
    return d


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["caption_bersih"] = d["caption_asli"].map(clean_caption)
    d["jumlah_karakter"] = d["caption_asli"].str.len()
    d["jumlah_kata"] = d["caption_bersih"].str.split().str.len().fillna(0).astype(int)
    d["daftar_hashtag"] = d["caption_asli"].map(lambda x: ", ".join(hashtags(x)))
    d["jumlah_hashtag"] = d["caption_asli"].map(lambda x: len(hashtags(x)))
    d["jumlah_mention"] = d["caption_asli"].map(lambda x: len(_MENTION.findall(x)))
    d["ada_pertanyaan"] = d["caption_asli"].str.contains(r"\?", regex=True).astype(int)
    low = d["caption_asli"].str.lower()
    d["ada_cta"] = low.map(lambda s: int(any(w in s for w in C.CTA_WORDS)))
    d["ada_emoji"] = d["caption_asli"].map(lambda s: int(bool(_EMOJI.search(s))))
    d["hari"] = d["tanggal"].dt.day_name().map(C.DAY_ID)
    d["jam"] = d["tanggal"].dt.hour
    d["akhir_pekan"] = d["tanggal"].dt.dayofweek.isin([5, 6]).astype(int)
    d["bulan"] = d["tanggal"].dt.to_period("M").astype(str)
    scrape_time = d["tanggal"].max()
    d["umur_hari"] = (scrape_time - d["tanggal"]).dt.total_seconds() / 86400.0   # kontrol "waktu terkumpul"
    d["durasi_video"] = d["durasi_video"].fillna(0.0) if "durasi_video" in d else 0.0
    return add_engagement(d)
