# Analitik Instagram BRIN & BRIDA — v2

Sistem analitik konten Instagram (BRIN, BRIDA Provinsi Jawa Timur, BRIDA Surabaya) berbasis **Streamlit**.
Versi 2 mengubah skrip analisis v1 menjadi aplikasi modular yang **teruji, terevaluasi, dan siap di-deploy**.

## Jalankan lokal
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Aplikasi langsung membaca CSV di `data/raw/` (atau unggah CSV lain dari sidebar). Tidak perlu menjalankan skrip lain dulu.

## Pengujian & evaluasi
```bash
pip install -r requirements-dev.txt
pytest --cov=src/ig_analytics               # 41 tes (unit + integrasi)
python scripts/run_pipeline.py              # analisis penuh + evaluasi + reports/evaluation_report.md
```

## Struktur
```
streamlit_app.py          # View/Controller (UI)
src/ig_analytics/
  config.py data.py features.py   # data & fitur (REI)
  stats.py nlp.py modeling.py     # metode analisis
  insights.py evaluation.py       # temuan, rekomendasi, evaluasi, orkestrasi
  viz.py export.py sus.py         # grafik, Excel, evaluasi pengguna
tests/  scripts/  docs/  reports/  data/raw/
```
Dokumentasi proses ada di `docs/` (kebutuhan, arsitektur, rencana uji, evaluasi, UAT/SUS, deploy, perubahan dari v1).

## Deploy ke Streamlit Community Cloud
Lihat `docs/06_deploy_streamlit.md` (push ke GitHub → pilih `streamlit_app.py` → Deploy).

## Batasan
Observasional; tidak ada data followers & teks komentar; likes hilang tidak acak; periode antar akun berbeda;
label topik otomatis perlu validasi manusia. Rekomendasi adalah usulan, bukan kebijakan instansi.
