"""Dashboard Streamlit: Analitik Instagram BRIN & BRIDA (v2).
Arsitektur: data -> fitur -> statistik/NLP/model -> evaluasi -> tampilan (lihat docs/02_arsitektur.md)."""
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from ig_analytics import config as C  # noqa: E402
from ig_analytics import data as D  # noqa: E402
from ig_analytics import evaluation as E  # noqa: E402
from ig_analytics import export, nlp, sus, viz  # noqa: E402
from ig_analytics import insights as I  # noqa: E402

st.set_page_config(page_title="Analitik Instagram BRIN & BRIDA", page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------- helpers
def show_fig(fig):
    st.plotly_chart(fig)


def show_df(df, **kw):
    st.dataframe(df, hide_index=True, **kw)


@st.cache_data(show_spinner="Memuat dan membersihkan data...")
def load(file_bytes):
    raw = D.load_raw(io.BytesIO(file_bytes)) if file_bytes else D.load_raw()
    return D.clean(raw), len(raw)


@st.cache_data(show_spinner="Menghitung statistik, topik NLP, dan temuan...")
def get_core(d, n_raw):
    return E.compute_core(d, n_raw)


@st.cache_data(show_spinner="Mengevaluasi model (CV berulang, uji permutasi) ~20 detik...")
def get_models(d):
    return E.compute_models(d)


# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("Sumber data & filter")
up = st.sidebar.file_uploader("Unggah CSV hasil scraping (opsional)", type="csv",
                              help="Kolom wajib: " + ", ".join(C.REQUIRED_COLS))
try:
    full, n_raw = load(up.getvalue() if up else None)
except (D.DataSchemaError, FileNotFoundError) as e:
    st.error(f"Data tidak dapat dimuat: {e}")
    st.stop()

accounts = sorted(full["akun"].unique())
sel = st.sidebar.multiselect("Akun", accounts, default=accounts)
dmin, dmax = full["tanggal"].min().date(), full["tanggal"].max().date()
rng = st.sidebar.date_input("Rentang tanggal", value=(dmin, dmax), min_value=dmin, max_value=dmax)
start, end = (rng if isinstance(rng, (tuple, list)) and len(rng) == 2 else (dmin, dmax))
d = full[full["akun"].isin(sel) & full["tanggal"].dt.date.between(start, end)].reset_index(drop=True)
if d.empty:
    st.warning("Tidak ada data pada filter ini.")
    st.stop()
st.sidebar.caption(f"{len(d)} unggahan terpilih dari {len(full)}. REI dihitung pada seluruh data sebelum filter.")

core = get_core(d, n_raw)

# ----------------------------------------------------------------------------- header
st.title("Analitik Media Sosial Instagram BRIN & BRIDA")
st.caption("Unit analisis: unggahan (bukan audiens). Seluruh angka dihitung langsung dari CSV; likes = -1 dianggap data hilang.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Unggahan", f"{len(d):,}")
c2.metric("Akun", d["akun"].nunique())
c3.metric("Likes valid", f"{d['like_tersedia'].mean():.0%}")
c4.metric("Median interaksi (likes+komentar)", f"{d['interaksi_tercatat'].median():,.0f}")

tabs = st.tabs(["Ringkasan", "Kualitas data", "EDA", "Statistik", "NLP topik", "Model prediktif",
                "Evaluasi sistem", "Rekomendasi", "Data & ekspor", "Metodologi"])

# ----------------------------------------------------------------------------- 0 ringkasan
with tabs[0]:
    st.subheader("Ringkasan per akun")
    show_df(core["account_summary"])
    a, b = st.columns(2)
    with a:
        show_fig(viz.format_mix(core["format_mix"]))
    with b:
        show_fig(viz.monthly_posts(d))
    st.subheader("Temuan utama (dihasilkan otomatis dari data)")
    show_df(core["findings"])

# ----------------------------------------------------------------------------- 1 kualitas
with tabs[1]:
    st.subheader("Quality gate")
    g = core["quality"]["gates"].copy()
    g["Lulus"] = g["Lulus"].map({True: "✅ Lulus", False: "⚠️ Perhatian"})
    show_df(g)
    st.caption("Gate yang gagal tidak menghentikan analisis, tetapi menandai batasan interpretasi.")
    show_df(core["quality"]["per_akun"])
    show_fig(viz.likes_valid_by_format(core["quality"]["missing_by_format"]))
    st.subheader("Apakah hilangnya likes acak?")
    show_df(core["missingness"])
    st.info("Bila p < 0,05, ketersediaan likes berkaitan dengan format. Analisis performa hanya memakai unggahan "
            "likes-valid sehingga bisa bias (mis. seluruh Image BRIDA Surabaya tidak punya likes).")

# ----------------------------------------------------------------------------- 2 EDA
with tabs[2]:
    a, b = st.columns(2)
    with a:
        show_fig(viz.heatmap_time(d))
    with b:
        show_fig(viz.scatter_words(d))
    st.subheader("Median interaksi + CI95 bootstrap")
    show_df(core["summary_format"])
    st.caption("Median dipakai karena interaksi sangat miring. Interaksi mentah antar akun tidak sebanding "
               "(skala akun berbeda) — gunakan REI untuk perbandingan lintas akun.")

# ----------------------------------------------------------------------------- 3 statistik
with tabs[3]:
    st.subheader("Perbedaan engagement antar format (REI)")
    st.markdown("**REI** = z-score robust dari log(1+interaksi) di dalam tiap akun; 0 = median akun itu sendiri.")
    show_fig(viz.box_rei(d))
    show_df(core["format_effect"])
    for acc, pw in core["pairwise"].items():
        if len(pw):
            st.markdown(f"**{acc}** — uji Mann-Whitney berpasangan (koreksi Holm)")
            show_df(pw)
    st.subheader("Korelasi fitur dengan REI (Spearman)")
    show_df(core["correlations"])

# ----------------------------------------------------------------------------- 4 NLP
with tabs[4]:
    tp = core["topics"]
    if not tp.get("ok"):
        st.warning(tp.get("note"))
    else:
        st.success(tp["note"])
        topics = tp["topics"].copy()
        key = f"labels_{tp['k']}_{tp['n_docs']}"
        topics["label_final"] = st.session_state.get(key, topics["label_otomatis"].tolist())
        st.markdown("**Beri nama topik** (kolom `label_final` bisa diedit) setelah membaca contoh caption di bawah.")
        edited = st.data_editor(
            topics[["topik_id", "label_final", "label_otomatis", "kata_kunci", "jumlah_caption", "koherensi_npmi"]],
            hide_index=True, key=key + "_ed",
            disabled=["topik_id", "label_otomatis", "kata_kunci", "jumlah_caption", "koherensi_npmi"])
        st.session_state[key] = edited["label_final"].tolist()
        topics["label_final"] = edited["label_final"].values
        topics["label_chart"] = topics.apply(lambda r: f"T{r['topik_id']}: {r['label_final']}", axis=1)
        st.download_button("Unduh label topik (CSV)", topics.to_csv(index=False).encode("utf-8-sig"), "label_topik.csv")
        a, b = st.columns(2)
        with a:
            show_fig(viz.topic_sizes(topics, "label_chart"))
        with b:
            show_fig(viz.topic_by_account(d, tp["assign"], topics, "label_chart"))
        show_fig(viz.topic_rei(d, tp["assign"], topics, "label_chart"))
        st.subheader("Contoh caption per topik (untuk validasi manual)")
        show_df(nlp.example_captions(d, tp["assign"]))
        st.subheader("Pemilihan k & perbandingan model")
        show_fig(viz.topic_sweep(tp["sweep"]))
        show_df(tp["sweep"].round(3))
        show_df(tp["compare"].round(3))
        st.caption(f"k disarankan otomatis = {tp['k_auto']}. Rentang k dibatasi 4–10 agar topik cukup granular.")
    st.subheader("Kata khas caption engagement tinggi vs rendah")
    show_fig(viz.log_odds_bar(core["log_odds"]))
    st.caption("Asosiasi kata, bukan sebab-akibat; kata dapat berkorelasi dengan akun/format tertentu.")

# ----------------------------------------------------------------------------- 5 model
with tabs[5]:
    st.markdown("Target: **engagement tinggi** = REI > 0 (di atas median akun sendiri), hanya pada unggahan likes-valid. "
                "Pembanding: baseline Dummy. Validasi: CV 5-fold × 3 ulangan + hold-out temporal + uji permutasi.")
    if st.button("Jalankan evaluasi model"):
        st.session_state["run_models"] = True
    if st.session_state.get("run_models"):
        m = get_models(d)
        st.success(m["verdict"])
        show_df(m["cv_summary"].round(3))
        a, b = st.columns(2)
        with a:
            show_fig(viz.cv_box(m["cv"]))
        with b:
            show_fig(viz.importance_bar(m["importance"]))
        st.markdown("**Hold-out temporal** (latih: unggahan lama, uji: 25% terbaru per akun)")
        show_df(m["holdout"].round(3))
        st.markdown("**Uji permutasi**")
        st.json(m["perm"])
        st.markdown("**Studi ablasi** — mengapa label REI, bukan interaksi mentah?")
        show_df(m["ablation"].round(3))
        st.caption(f"n pemodelan = {m['n_model']}. Fitur 'format' mendominasi. Format berasosiasi dengan engagement, "
                   "tetapi konten tiap format tidak identik dan likes hilang tidak acak.")
    else:
        st.info("Klik tombol untuk menghitung (±20 detik, hasil di-cache).")

# ----------------------------------------------------------------------------- 6 evaluasi
with tabs[6]:
    st.subheader("A. Evaluasi data")
    show_df(core["quality"]["gates"])
    st.subheader("B. Evaluasi model NLP")
    if core["topics"].get("ok"):
        show_df(core["topics"]["compare"].round(3))
        st.caption("Koherensi NPMI makin tinggi makin baik; diversitas = proporsi kata unik antar topik.")
    st.subheader("C. Evaluasi model prediktif")
    if st.session_state.get("run_models"):
        mm = get_models(d)
        show_df(mm["cv_summary"][["Model", "ROC-AUC", "PR-AUC", "F1", "Balanced acc"]].round(3))
        st.write(mm["verdict"])
    else:
        st.info("Jalankan di tab 'Model prediktif' terlebih dahulu.")
    st.subheader("D. Evaluasi perangkat lunak (pengujian)")
    ts = E.load_test_summary()
    if ts:
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Tes dijalankan", ts["tests_run"])
        t2.metric("Lulus", ts["passed"])
        t3.metric("Gagal/Error", ts["failures"] + ts["errors"])
        t4.metric("Durasi (dtk)", ts["seconds"])
        st.caption("Ringkasan dari `python scripts/run_pipeline.py` (juga dijalankan otomatis oleh CI).")
    else:
        st.info("Belum ada reports/test_summary.json. Jalankan `python scripts/run_pipeline.py`.")
    st.subheader("E. Evaluasi pengguna (SUS)")
    st.markdown("Unduh templat, isi jawaban responden (1–5), lalu unggah. Butir pertanyaan ada di `docs/05_uat_sus.md`.")
    st.download_button("Templat SUS (CSV)", sus.template().to_csv(index=False).encode("utf-8"), "templat_sus.csv")
    sf = st.file_uploader("Unggah respons SUS (CSV)", type="csv", key="sus_up")
    if sf:
        try:
            res = sus.score_frame(pd.read_csv(sf))
            if "Responden" not in res.columns:
                res["Responden"] = [f"R{i + 1}" for i in range(len(res))]
            st.metric("Rata-rata SUS", f"{res['Skor SUS'].mean():.1f}", help="Rata-rata industri ≈ 68")
            show_df(res[["Responden", "Skor SUS", "Kategori"]])
            show_fig(viz.sus_hist(res))
        except ValueError as e:
            st.error(str(e))

# ----------------------------------------------------------------------------- 7 rekomendasi
with tabs[7]:
    st.subheader("Prioritas masalah")
    show_df(core["priority"])
    st.caption("Skor = dampak × kekuatan bukti × keterkendalian (1–5), penilaian analis — bukan pengukuran eksternal.")
    st.subheader("Rencana aksi (usulan)")
    verdict = get_models(d)["verdict"] if st.session_state.get("run_models") else None
    action = I.action_plan(d, verdict)
    show_df(action)
    st.caption("Penanggung jawab, waktu, dan KPI adalah usulan yang perlu dikonfirmasi pengelola akun/instansi.")

# ----------------------------------------------------------------------------- 8 data
with tabs[8]:
    cols = ["akun", "tanggal", "format", "caption_asli", "jumlah_kata", "jumlah_hashtag", "likes", "komentar", "views",
            "interaksi_tercatat", "rei", "engagement_tinggi", "url_post"]
    show_df(d[cols], height=420)
    st.download_button("Unduh data terfilter (CSV)", d[cols].to_csv(index=False).encode("utf-8-sig"), "data_terfilter.csv")
    models_cached = get_models(d) if st.session_state.get("run_models") else None
    st.download_button("Unduh workbook Excel lengkap", export.build_workbook(d, core, models_cached,
                                                                           I.action_plan(d)),
                       "Hasil_Analisis_Instagram.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ----------------------------------------------------------------------------- 9 metodologi
with tabs[9]:
    st.markdown("""
**Alur (CRISP-DM)**: pemahaman bisnis → audit data → persiapan (likes −1 = hilang) → pemodelan (statistik, NLP, prediktif) → evaluasi → penyajian.

**Metrik engagement relatif (REI)**: interaksi BRIN ≈ 30× akun BRIDA, sehingga angka mentah hanya mencerminkan ukuran akun
(studi ablasi membuktikan: tebakan "akun mana" saja sudah ROC-AUC ≈ 0,9 terhadap label mentah, ≈ 0,5 terhadap REI).

**Statistik**: Kruskal-Wallis + epsilon², Mann-Whitney + Cliff's delta, koreksi Holm, bootstrap CI95, chi-square untuk pola data hilang.

**NLP**: TF-IDF 1–2 gram, token identitas akun dibuang, NMF dengan k dipilih dari koherensi NPMI + stabilitas + diversitas
(dibandingkan LDA). Label topik otomatis dan **wajib divalidasi manusia**.

**Model prediktif**: Regresi Logistik & Random Forest vs baseline; CV berulang, hold-out temporal, uji permutasi, permutation importance.

**Batasan**: sampel 100 unggahan/akun dengan periode berbeda; likes hilang tidak acak; tanpa followers dan teks komentar
(tidak ada sentimen/engagement rate); observasional — tidak membuktikan sebab-akibat; rekomendasi berupa usulan.
""")
