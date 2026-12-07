# 07 — Perubahan dari v1

| Aspek | v1 | v2 |
|---|---|---|
| Struktur | `analysis.py` + `app.py` (monolit) | paket modular 11 modul + tests + CI |
| Alur | jalankan `analysis.py` → baru dashboard (.bat Windows) | dashboard menghitung langsung dari CSV; lintas-platform |
| Dashboard | menampilkan sheet Excel mentah (`header=None`) | grafik interaktif, filter akun/tanggal, unggah CSV |
| Metode statistik | rata-rata/median deskriptif | + REI, bootstrap CI, Kruskal-Wallis, Mann-Whitney + Holm, Cliff's δ, chi-square pola hilang |
| NLP | NMF k=6 tetap, label manual | k dipilih metrik, NMF vs LDA, token merek dibuang, label bisa diedit, log-odds kata |
| Prediktif | tidak ada | LR/RF vs baseline, CV berulang, hold-out temporal, uji permutasi, importance, ablasi |
| Evaluasi | tidak ada | 4 lapis (data, model, perangkat lunak, pengguna/SUS) |
| Teks temuan | ditulis tangan | dihasilkan dari data |
| Pengujian | tidak ada | 41 tes + CI GitHub Actions |
| Dokumentasi | README + draf laporan | 7 dokumen proses + laporan evaluasi otomatis |
