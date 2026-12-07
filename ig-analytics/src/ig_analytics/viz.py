"""Lapisan tampilan (View): semua grafik Plotly dibuat di sini agar app.py tetap tipis dan grafik bisa diuji."""
from __future__ import annotations

import pandas as pd
import plotly.express as px

from . import config as C

TEMPLATE = "plotly_white"


def _fin(fig, title=None, height=380):
    fig.update_layout(template=TEMPLATE, title=title, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      legend_title_text="")
    return fig


def likes_valid_by_format(miss: pd.DataFrame):
    return _fin(px.bar(miss, x="format", y="likes_valid_%", color="akun", barmode="group", text="n",
                       labels={"likes_valid_%": "Likes valid (%)", "format": "Format"}),
                "Kelengkapan likes per format (label = jumlah unggahan)")


def format_mix(mix: pd.DataFrame):
    return _fin(px.bar(mix, x="akun", y="Persen", color="format", barmode="stack", text="Jumlah"),
                "Komposisi format unggahan (%)")


def monthly_posts(d: pd.DataFrame):
    m = d.groupby(["bulan", "akun"]).size().reset_index(name="Jumlah")
    return _fin(px.line(m, x="bulan", y="Jumlah", color="akun", markers=True), "Unggahan per bulan")


def box_rei(d: pd.DataFrame):
    v = d[d["rei"].notna()]
    return _fin(px.box(v, x="format", y="rei", color="akun", points="all",
                       labels={"rei": "REI (z-robust log interaksi)"}), "Engagement relatif (REI) per format")


def heatmap_time(d: pd.DataFrame):
    return _fin(px.density_heatmap(d, x="jam", y="hari", nbinsx=24, category_orders={"hari": C.DAY_ORDER[::-1]},
                                   color_continuous_scale="Blues"), "Waktu unggah (jumlah)")


def scatter_words(d: pd.DataFrame):
    v = d[d["rei"].notna()]
    return _fin(px.scatter(v, x="jumlah_kata", y="rei", color="akun", hover_data=["format", "url_post"]),
                "Panjang caption vs REI")


def topic_sweep(sweep: pd.DataFrame):
    long = sweep.melt(id_vars="k", value_vars=["Koherensi NPMI", "Diversitas", "Stabilitas"],
                      var_name="Metrik", value_name="Nilai")
    return _fin(px.line(long, x="k", y="Nilai", color="Metrik", markers=True), "Pemilihan jumlah topik (k)")


def topic_sizes(topics: pd.DataFrame, label_col: str):
    return _fin(px.bar(topics, x="jumlah_caption", y=label_col, orientation="h",
                       color="koherensi_npmi", color_continuous_scale="Viridis"), "Ukuran & koherensi topik", 420)


def topic_by_account(d: pd.DataFrame, assign: pd.DataFrame, topics: pd.DataFrame, label_col: str):
    m = d.merge(assign, on="url_post").merge(topics[["topik_id", label_col]], on="topik_id")
    t = m.groupby(["akun", label_col]).size().reset_index(name="Jumlah")
    return _fin(px.bar(t, x="akun", y="Jumlah", color=label_col, barmode="stack"), "Sebaran topik per akun", 420)


def topic_rei(d: pd.DataFrame, assign: pd.DataFrame, topics: pd.DataFrame, label_col: str):
    m = d.merge(assign, on="url_post").merge(topics[["topik_id", label_col]], on="topik_id")
    m = m[m["rei"].notna()]
    return _fin(px.box(m, x=label_col, y="rei", points="all"), "REI menurut topik", 420)


def cv_box(cv: pd.DataFrame):
    return _fin(px.box(cv, x="Model", y="ROC-AUC", points="all"), "ROC-AUC per fold (CV berulang)")


def importance_bar(imp: pd.DataFrame):
    return _fin(px.bar(imp.sort_values("Penurunan ROC-AUC"), x="Penurunan ROC-AUC", y="Fitur", orientation="h",
                       error_x="SD antar fold"), "Permutation importance")


def log_odds_bar(lo: pd.DataFrame):
    return _fin(px.bar(lo.sort_values("z"), x="z", y="kata", color="kecenderungan", orientation="h"),
                "Kata khas engagement tinggi vs rendah (z log-odds)", 460)


def sus_hist(df: pd.DataFrame):
    return _fin(px.bar(df, x="Responden", y="Skor SUS", color="Kategori"), "Skor SUS per responden")
