"""Temuan, prioritas masalah, dan rencana aksi DIHASILKAN dari data (angka tidak ditulis manual),
sehingga tetap benar bila CSV diganti. Tetap observasional: tidak ada klaim sebab-akibat."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import stats as S


def account_summary(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("akun")
    out = g.agg(Unggahan=("url_post", "size"), Likes_valid=("like_tersedia", "sum"),
                Median_interaksi=("interaksi_tercatat", "median"), Rata_komentar=("komentar", "mean"),
                Median_kata_caption=("jumlah_kata", "median"), Rata_hashtag=("jumlah_hashtag", "mean"),
                Tgl_awal=("tanggal", "min"), Tgl_akhir=("tanggal", "max")).reset_index()
    out["Likes_valid_%"] = (out["Likes_valid"] / out["Unggahan"] * 100).round(1)
    out["Rentang_hari"] = (out["Tgl_akhir"] - out["Tgl_awal"]).dt.days + 1
    out["Unggahan_per_minggu"] = (out["Unggahan"] / (out["Rentang_hari"] / 7)).round(2)
    return out


def format_mix(d: pd.DataFrame) -> pd.DataFrame:
    t = d.groupby(["akun", "format"]).size().reset_index(name="Jumlah")
    t["Persen"] = (t["Jumlah"] / t.groupby("akun")["Jumlah"].transform("sum") * 100).round(1)
    return t


def findings(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    miss = S.missingness_tests(d)
    for _, r in miss.iterrows():
        part = d[d["akun"] == r["Akun"]]
        pct = 100 * (1 - part["like_tersedia"].mean())
        cv_ = r["Cramer's V"]
        if np.isfinite(r["p"]):
            bukti = f"{pct:.0f}% unggahan tanpa likes valid; {r['Catatan'].lower()} (p={r['p']:.3g}, V={cv_:.2f})"
        else:
            bukti = f"{pct:.0f}% unggahan tanpa likes valid"
        rows.append({"Akun": r["Akun"], "Temuan": "Likes tidak tersedia", "Bukti": bukti,
                     "Interpretasi terbatas": "Analisis performa hanya pada unggahan likes-valid; dapat bias bila hilangnya likes tidak acak."})
    fe = S.format_effect_by_account(d)
    for _, r in fe.iterrows():
        rows.append({"Akun": r["Cakupan"], "Temuan": "Perbedaan engagement antar format (REI)",
                     "Bukti": f"Kruskal-Wallis H={r['H']:.1f}, p={r['p']:.3g}, epsilon^2={r['epsilon^2']:.2f} (n={int(r['n'])})"
                     if np.isfinite(r["H"]) else "Data tidak cukup",
                     "Interpretasi terbatas": f"{r['Kesimpulan']}. Asosiasi, bukan bukti bahwa format menyebabkan engagement."})
    for acc, part in d.groupby("akun"):
        pw = S.pairwise_mannwhitney(part, "rei", "format")
        if not len(pw):
            continue
        for _, r in pw[pw["Signifikan (a=0.05)"]].iterrows():
            hi, lo = (r["Grup A"], r["Grup B"]) if r["Median A"] > r["Median B"] else (r["Grup B"], r["Grup A"])
            delta = abs(r["Cliff's delta"])
            rows.append({"Akun": acc, "Temuan": f"{hi} > {lo}",
                         "Bukti": f"p(Holm)={r['p (Holm)']:.3g}, Cliff's delta={delta:.2f} ({r['Efek']})",
                         "Interpretasi terbatas": "Perbandingan di dalam akun yang sama; konten tiap format tidak identik."})
    span = d.groupby("akun")["tanggal"].agg(lambda s: (s.max() - s.min()).days + 1)
    rows.append({"Akun": "Lintas akun", "Temuan": "Jendela waktu sampel berbeda",
                 "Bukti": "; ".join(f"{k}: {v} hari" for k, v in span.items()),
                 "Interpretasi terbatas": "Jumlah unggahan/rata-rata antar akun tidak setara waktunya."})
    rows.append({"Akun": "Lintas akun", "Temuan": "Teks komentar & jumlah followers tidak tersedia",
                 "Bukti": "Hanya jumlah komentar yang ada", "Interpretasi terbatas":
                 "Tidak ada analisis sentimen audiens dan tidak ada engagement rate berbasis followers."})
    return pd.DataFrame(rows)


def priority_issues(d: pd.DataFrame) -> pd.DataFrame:
    """Skor = dampak x bukti x keterkendalian (skala 1-5, penilaian analis; bukan pengukuran eksternal).
    Kolom 'Bukti data' dihitung otomatis."""
    low = d.groupby("akun")["like_tersedia"].mean()
    worst = low.idxmin()
    span = d.groupby("akun")["tanggal"].agg(lambda s: (s.max() - s.min()).days + 1)
    miss = S.missingness_tests(d)
    nonrandom = miss[miss["p"] < 0.05]["Akun"].tolist()
    items = [
        ("P1", "Kelengkapan likes tidak konsisten", f"Likes valid terendah {low.min():.0%} ({worst}); tertinggi {low.max():.0%}", 5, 5, 4,
         "Likes disembunyikan pemilik akun atau gagal diambil scraper (tidak bisa dipastikan dari CSV).",
         "Bandingkan beberapa URL dengan tampilan publik Instagram; catat status pengambilan."),
        ("P2", "Hilangnya likes tidak acak", f"Terkait format pada: {', '.join(nonrandom) if nonrandom else 'tidak ada akun'}",
         5, 4, 4, "Kemungkinan kebijakan menyembunyikan likes pada format tertentu.",
         "Ulangi scraping + periksa pengaturan 'sembunyikan jumlah suka' per unggahan."),
        ("P3", "Periode sampel antar akun berbeda", f"Rentang {span.min()}–{span.max()} hari",
         4, 5, 5, "Desain sampel '100 unggahan terakhir', bukan periode kalender yang sama.",
         "Tetapkan rentang tanggal yang sama pada pengumpulan lanjutan."),
        ("P4", "Tidak ada teks komentar & followers", "Hanya jumlah komentar tersedia", 4, 5, 2,
         "Keterbatasan sumber data/kebijakan platform.", "Tentukan sumber data yang sah dan disetujui instansi."),
        ("P5", "Label topik otomatis perlu validasi manusia", "Topik dibentuk NMF; label = kata kunci teratas", 3, 4, 5,
         "Model mengelompokkan pola kata, bukan makna.", "Tinjau contoh caption tiap topik lalu beri nama (tersedia di tab NLP)."),
    ]
    df = pd.DataFrame(items, columns=["ID", "Masalah", "Bukti data", "Dampak", "Kekuatan bukti", "Keterkendalian",
                                      "Akar penyebab (dugaan)", "Validasi yang diperlukan"])
    df["Skor prioritas"] = df["Dampak"] * df["Kekuatan bukti"] * df["Keterkendalian"]
    return df.sort_values("Skor prioritas", ascending=False).reset_index(drop=True)


def action_plan(d: pd.DataFrame, model_verdict: str | None = None) -> pd.DataFrame:
    low = d.groupby("akun")["like_tersedia"].mean()
    base = f"baseline: likes valid {low.min():.0%}–{low.max():.0%}"
    rows = [
        ("A1", "Standarisasi pencatatan metrik", "Log per unggahan: URL, tanggal, format, likes (tersedia/tidak), komentar, views, waktu ambil data",
         "Admin media sosial", "Bulan 1", f">=95% unggahan bermetrik lengkap ({base})", "Audit bulanan"),
        ("A2", "Samakan periode & definisi metrik lintas akun", "Bandingkan pada rentang kalender yang sama dan gunakan REI",
         "Tim analitik", "Tiap bulan", "Semua akun dievaluasi pada rentang tanggal sama", "Laporan komparatif bulanan"),
        ("A3", "Uji format secara terkontrol", "Rencanakan eksperimen (A/B sederhana): topik sama, format berbeda, waktu tayang sebanding",
         "Tim konten", "Bulan 1–2", "Minimal 8 unggahan per format per akun", "Ulangi uji Kruskal-Wallis (tab Statistik)"),
        ("A4", "Validasi label topik NLP", "Tinjau kata kunci & contoh caption, sepakati nama topik",
         "Tim analitik + editor", "Bulan 1", "100% topik berlabel", "Tinjau sampel caption tiap topik"),
        ("A5", "Evaluasi respons audiens yang sah", "Rancang survei/umpan balik yang disetujui instansi bila dibutuhkan",
         "Pengelola akun", "Bulan 2–3", "Indikator respons terdefinisi & sumber terdokumentasi", "Review triwulanan"),
    ]
    df = pd.DataFrame(rows, columns=["ID", "Rekomendasi", "Aktivitas", "Penanggung jawab (usulan)", "Waktu",
                                     "KPI (usulan)", "Evaluasi"])
    if model_verdict:
        df["Catatan"] = ""
        df.loc[df["ID"] == "A3", "Catatan"] = "Hasil model: " + model_verdict
    return df
