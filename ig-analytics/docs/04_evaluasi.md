# 04 — Evaluasi Sistem

Evaluasi dilakukan pada **empat lapisan**. Angka di bawah berasal dari dataset yang diberikan
(`reports/evaluation_report.md` dibuat ulang otomatis oleh `scripts/run_pipeline.py`).

## A. Evaluasi data (quality gate)
| Pemeriksaan | Hasil |
|---|---|
| ≥ 30 unggahan/akun | Lulus (100 per akun) |
| Timestamp terbaca ≥ 99% | Lulus |
| Likes valid ≥ 80% di tiap akun | **Gagal** — BRIDA Surabaya 47%, Jatim 80%, BRIN 99% |
| Tanpa duplikat | Lulus |
| Periode antar akun sebanding | **Gagal** — 70 s.d. 326 hari |

Temuan tambahan: hilangnya likes **tidak acak** pada kedua akun BRIDA (chi-square vs format, p < 0,001; Cramér's V ≈ 0,41–0,42).
Seluruh 16 unggahan Image BRIDA Surabaya tidak punya likes. Dampak: analisis performa hanya mewakili unggahan likes-valid.

## B. Evaluasi model NLP
- k dipilih dari skor gabungan **koherensi NPMI + stabilitas (Jaccard, subsample 80%, 6 ulangan) + diversitas**, rentang k = 4–10 (k < 4 selalu "stabil" secara trivial, tetapi terlalu kasar).
- k terpilih = 9; skor k = 4 dan 6 hampir setara — pemilihan k bersifat heuristik, bukan kebenaran mutlak.
- Perbandingan pada k yang sama: **NMF + TF-IDF** koherensi 0,50 / diversitas 0,93 vs **LDA** 0,21 / 0,73 → NMF dipakai.
- Token identitas akun (brida, brin, risetinovasi, …) dibuang; tanpa itu topik hanya memisahkan akun (k = 3 ≈ 3 akun).
- Validasi manusia tetap wajib: tab NLP menyediakan contoh caption dan kolom label yang bisa diedit.

## C. Evaluasi model prediktif ("engagement tinggi")
Target: REI > 0 (di atas median akunnya sendiri), n = 226 unggahan likes-valid.

| Model | ROC-AUC (CV 5×3) | CI95 | PR-AUC | Balanced acc |
|---|---|---|---|---|
| Baseline (Dummy) | 0,50 | — | 0,50 | 0,50 |
| Regresi Logistik | 0,78 | 0,74–0,81 | 0,78 | 0,72 |
| Random Forest | 0,78 | 0,75–0,81 | 0,79 | 0,70 |

- Hold-out temporal (latih lama → uji 25% terbaru per akun): AUC 0,76 (LR), 0,77 (RF) — tidak runtuh saat diuji ke depan.
- Uji permutasi (100×): AUC acak ≈ 0,50, p = 0,010.
- Permutation importance: **format** jauh dominan (penurunan AUC ≈ 0,17), lalu panjang caption dan umur unggahan; jam, hashtag, akhir pekan ≈ 0.
- **Studi ablasi**: tebakan "akun mana" saja menghasilkan AUC ≈ 0,92 terhadap label interaksi mentah (label hanya mencerminkan ukuran akun) tetapi ≈ 0,44–0,5 terhadap label REI → REI menghilangkan perancu skala akun.
- **Cara membaca**: model menangkap asosiasi (terutama format) — bukan sebab-akibat. CI dari lipatan CV berulang bersifat perkiraan karena fold saling bergantung.

## D. Evaluasi perangkat lunak
41 tes otomatis (lihat `03_rencana_pengujian.md`), pipeline penuh ± 35 dtk, CI di dua versi Python.

## E. Evaluasi pengguna
Gunakan SUS (`05_uat_sus.md`); unggah hasilnya di tab *Evaluasi sistem* untuk skor otomatis.

## Perubahan hasil dibanding v1 (yang perlu Anda sadari)
| Hal | v1 | v2 | Alasan |
|---|---|---|---|
| Jumlah topik | 6 (tetap) | 9 (dipilih metrik) | Pemilihan berbasis koherensi/stabilitas |
| Label topik | Ditulis manual di kode | Otomatis + bisa diedit pengguna | Label manual salah bila data berubah |
| Perbandingan antar akun | Rata-rata mentah | REI + median + CI95 | Skala akun berbeda ~30× |
| Klaim format | "Komposisi format" saja | Uji signifikansi + efek | Sidecar > Image (Jatim, δ=0,73); Sidecar > Video (BRIN, δ=0,52); Surabaya tidak ada bukti beda |
