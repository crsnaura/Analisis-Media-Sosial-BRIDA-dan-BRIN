# 03 — Rencana & Hasil Pengujian

Jalankan: `pytest --cov=src/ig_analytics` atau `python scripts/run_pipeline.py` (menulis `reports/test_summary.json`).

| Tingkat | Yang diuji | Contoh kasus | Berkas |
|---------|-----------|--------------|--------|
| Unit | Aturan data | likes −1 → NaN (bukan 0); interaksi NaN bila likes hilang; duplikat dibuang; skema salah ditolak | test_data_features.py |
| Unit | Fitur | pembersihan caption/hashtag; REI berpusat di 0 per akun; deret konstan tak membuat crash | test_data_features.py |
| Unit | Statistik | Holm nilai-tahu; Cliff's delta ekstrem; bootstrap reprodusibel; Kruskal mendeteksi efek yang ditanam & tidak mendeteksi noise | test_stats.py |
| Unit | NLP | koherensi NPMI memihak kata yang sering muncul bersama; diversitas; NMF memulihkan 3 tema sintetis; data kecil tidak crash | test_nlp_model.py |
| Unit | Model | baseline = AUC 0,5; model > baseline bila ada sinyal; CV deterministik; ablasi label naif vs REI | test_nlp_model.py |
| Unit | SUS | skor ekstrem 0/50/100, input tak valid ditolak | test_nlp_model.py |
| Integrasi | Dataset nyata | 300 unggahan, 3 akun, 74 likes hilang; seluruh bagian `compute_core` terisi; Excel valid | test_integration.py |
| Tampilan | Grafik | semua figur Plotly terbentuk (dilewati bila plotly tak terpasang) | test_viz.py |
| Sistem | End-to-end | `scripts/run_pipeline.py` sukses & menulis laporan | CI |

**Hasil terakhir (dijalankan pada pengembangan):** 41 tes, 40 lulus, 0 gagal, 1 dilewati (`test_viz`, karena plotly tidak
terpasang di lingkungan pengembangan; berjalan di CI). Catat hasil CI/coverage Anda sendiri di sini setelah push.

## Uji penerimaan (UAT) manual — centang saat demo
- [ ] Aplikasi terbuka tanpa error; 10 tab tampil
- [ ] Filter akun & tanggal mengubah angka di semua tab
- [ ] Unggah CSV tanpa kolom `likesCount` → pesan error jelas
- [ ] Label topik dapat diedit dan grafik ikut berubah
- [ ] Tombol evaluasi model menampilkan kesimpulan + tabel
- [ ] Unduhan Excel & CSV terbuka normal
