"""Lapisan data: pemuatan, validasi skema, pembersihan, dan laporan kualitas."""
from __future__ import annotations

import re
from pathlib import Path
from typing import IO, Union

import numpy as np
import pandas as pd

from . import config as C
from .features import add_features

Source = Union[str, Path, IO]


class DataSchemaError(ValueError):
    """Dilempar bila CSV tidak memenuhi kolom wajib."""


def find_default_csv() -> Path:
    files = sorted(C.DATA_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Tidak ada CSV di {C.DATA_DIR}. Letakkan hasil scraping di folder itu.")
    return files[-1]


def load_raw(source: Source | None = None) -> pd.DataFrame:
    """Baca hanya kolom yang dibutuhkan (file sumber punya 1.800+ kolom)."""
    src = source if source is not None else find_default_csv()
    df = pd.read_csv(src, usecols=lambda c: c in C.KEEP_COLS, low_memory=False)
    validate_schema(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in C.REQUIRED_COLS if c not in df.columns]
    if missing:
        raise DataSchemaError(f"Kolom wajib tidak ditemukan: {missing}")
    if len(df) == 0:
        raise DataSchemaError("CSV tidak berisi baris data.")


def _account_name(url: str) -> str:
    if url in C.ACCOUNT_MAP:
        return C.ACCOUNT_MAP[url]
    m = re.search(r"instagram\.com/([^/?#]+)", str(url))
    return m.group(1) if m else str(url)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw -> data bersih. Aturan penting:
    - Akun ditentukan dari inputUrl (bukan ownerUsername).
    - likesCount < 0 (mis. -1) = data hilang (NaN), BUKAN nol.
    - interaksi_tercatat = likes + komentar hanya bila likes tersedia.
    """
    validate_schema(raw)
    d = raw.copy()
    d["akun"] = d["inputUrl"].map(_account_name)
    d["tanggal"] = (pd.to_datetime(d["timestamp"], errors="coerce", utc=True)
                    .dt.tz_convert(C.TIMEZONE).dt.tz_localize(None))
    d["caption_asli"] = d["caption"].fillna("").astype(str)
    d["format"] = d["type"].fillna("Tidak diketahui").astype(str).str.title()
    likes_raw = pd.to_numeric(d["likesCount"], errors="coerce")
    d["likes"] = likes_raw.where(likes_raw >= 0, np.nan)
    d["komentar"] = pd.to_numeric(d["commentsCount"], errors="coerce").clip(lower=0)
    d["views"] = pd.to_numeric(d["videoPlayCount"], errors="coerce") if "videoPlayCount" in d else np.nan
    d["durasi_video"] = pd.to_numeric(d["videoDuration"], errors="coerce") if "videoDuration" in d else np.nan
    d["like_tersedia"] = d["likes"].notna()
    d["interaksi_tercatat"] = (d["likes"] + d["komentar"]).where(d["like_tersedia"])
    d["url_post"] = d["url"].fillna("").astype(str)
    key = "id" if "id" in d.columns else "url_post"
    d = d.drop_duplicates(subset=[key]).dropna(subset=["tanggal"]).reset_index(drop=True)
    return add_features(d)


def load_clean(source: Source | None = None) -> pd.DataFrame:
    return clean(load_raw(source))


def quality_report(d: pd.DataFrame, n_raw: int | None = None) -> dict:
    """Ringkasan kualitas + 'quality gate' (lulus/gagal) yang ditampilkan di aplikasi."""
    g = C.GATES
    per_acc = d.groupby("akun").agg(
        n=("url_post", "size"), likes_valid=("like_tersedia", "sum"),
        tgl_awal=("tanggal", "min"), tgl_akhir=("tanggal", "max"))
    per_acc["likes_valid_%"] = (per_acc.likes_valid / per_acc.n * 100).round(1)
    per_acc["rentang_hari"] = (per_acc.tgl_akhir - per_acc.tgl_awal).dt.days + 1
    miss_fmt = (d.groupby(["akun", "format"]).agg(n=("url_post", "size"), likes_valid=("like_tersedia", "sum"))
                .reset_index())
    miss_fmt["likes_valid_%"] = (miss_fmt.likes_valid / miss_fmt.n * 100).round(1)
    dup = 0 if n_raw is None else n_raw - len(d)
    gates = [
        ("Setiap akun punya >= %d unggahan" % g["min_posts_per_account"],
         bool((per_acc.n >= g["min_posts_per_account"]).all()), f"min = {int(per_acc.n.min())}"),
        ("Timestamp terbaca >= %.0f%%" % (g["min_timestamp_parse_rate"] * 100),
         True if n_raw is None else (len(d) / max(n_raw, 1)) >= g["min_timestamp_parse_rate"],
         "baris terbuang: %d" % dup),
        ("Likes valid >= %.0f%% di setiap akun" % (g["min_likes_valid_rate"] * 100),
         bool((per_acc["likes_valid_%"] >= g["min_likes_valid_rate"] * 100).all()),
         "min = %.1f%%" % per_acc["likes_valid_%"].min()),
        ("Tidak ada duplikat url", bool(d["url_post"].is_unique), ""),
        ("Periode antar akun sebanding (rasio rentang <= 2x)",
         bool(per_acc.rentang_hari.max() / max(per_acc.rentang_hari.min(), 1) <= 2),
         "rentang %d-%d hari" % (per_acc.rentang_hari.min(), per_acc.rentang_hari.max())),
    ]
    return {"per_akun": per_acc.reset_index(), "missing_by_format": miss_fmt,
            "gates": pd.DataFrame(gates, columns=["Pemeriksaan", "Lulus", "Detail"]),
            "n_rows": len(d), "n_dup_dropped": dup}
