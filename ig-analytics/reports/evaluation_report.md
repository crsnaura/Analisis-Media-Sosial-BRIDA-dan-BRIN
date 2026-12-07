# Laporan Evaluasi Sistem (otomatis)

## 1. Quality gate data

| Pemeriksaan                                        | Lulus   | Detail              |
|:---------------------------------------------------|:--------|:--------------------|
| Setiap akun punya >= 30 unggahan                   | True    | min = 100           |
| Timestamp terbaca >= 99%                           | True    | baris terbuang: 0   |
| Likes valid >= 80% di setiap akun                  | False   | min = 47.0%         |
| Tidak ada duplikat url                             | True    |                     |
| Periode antar akun sebanding (rasio rentang <= 2x) | False   | rentang 70-326 hari |

## 2. Evaluasi model topik

k terpilih: **9** (TF-IDF (1-2 gram) + NMF; k=9 dipilih otomatis dari skor gabungan koherensi/stabilitas/diversitas.)

|   k |   Koherensi NPMI |   Diversitas |   Stabilitas |   Error rekonstruksi |   Skor gabungan |
|----:|-----------------:|-------------:|-------------:|---------------------:|----------------:|
|   4 |            0.446 |        0.95  |        0.712 |               16.363 |           1.307 |
|   5 |            0.394 |        0.9   |        0.765 |               16.226 |          -2.094 |
|   6 |            0.471 |        0.95  |        0.674 |               16.113 |           1.306 |
|   7 |            0.496 |        0.929 |        0.64  |               15.997 |           0.18  |
|   8 |            0.453 |        0.912 |        0.645 |               15.89  |          -1.924 |
|   9 |            0.502 |        0.933 |        0.703 |               15.795 |           1.837 |
|  10 |            0.478 |        0.94  |        0.592 |               15.712 |          -0.613 |

| Model        |   Koherensi NPMI |   Diversitas |
|:-------------|-----------------:|-------------:|
| NMF + TF-IDF |            0.502 |        0.933 |
| LDA + Count  |            0.214 |        0.733 |

## 3. Evaluasi model prediktif

| Model            |   ROC-AUC |   PR-AUC |    F1 |   Balanced acc |   ROC-AUC CI95 bawah |   ROC-AUC CI95 atas |
|:-----------------|----------:|---------:|------:|---------------:|---------------------:|--------------------:|
| Baseline (Dummy) |     0.5   |    0.496 | 0     |          0.5   |                0.5   |               0.5   |
| Random Forest    |     0.779 |    0.792 | 0.697 |          0.704 |                0.745 |               0.814 |
| Regresi Logistik |     0.776 |    0.777 | 0.721 |          0.724 |                0.744 |               0.808 |

Hold-out temporal:

| Model            |   n latih |   n uji |   ROC-AUC |   PR-AUC |    F1 |   Balanced acc |   Brier |
|:-----------------|----------:|--------:|----------:|---------:|------:|---------------:|--------:|
| Baseline (Dummy) |       169 |      57 |     0.5   |    0.386 | 0.557 |          0.5   |   0.258 |
| Regresi Logistik |       169 |      57 |     0.761 |    0.719 | 0.64  |          0.692 |   0.207 |
| Random Forest    |       169 |      57 |     0.771 |    0.698 | 0.632 |          0.666 |   0.217 |

Uji permutasi: {'ROC-AUC': 0.7795153806495962, 'ROC-AUC acak (rata-rata)': 0.4977612123486997, 'p-value': 0.009900990099009901, 'n_permutasi': 100}

**Kesimpulan:** Model terbaik (Random Forest) memiliki ROC-AUC 0.78 (CI95 0.74–0.81), signifikan lebih baik dari kebetulan (p=0.010). Kekuatan prediksi sedang; ini asosiasi, bukan sebab-akibat.

Studi ablasi:

| Skenario                                                       | Fitur                                                                                                                                    |   ROC-AUC | Arti                                          |
|:---------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------|----------:|:----------------------------------------------|
| Label naif (interaksi mentah > median global)                  | hanya identitas akun                                                                                                                     |     0.921 | tinggi = label hanya mencerminkan ukuran akun |
| Label REI (di atas median akunnya sendiri)                     | hanya identitas akun                                                                                                                     |     0.444 | ~0.5 = label bebas dari efek ukuran akun      |
| Label REI | fitur: Konten (format, panjang, hashtag, CTA, ...) | jumlah_kata, jumlah_hashtag, jumlah_mention, ada_pertanyaan, ada_cta, ada_emoji, durasi_video, format                                    |     0.754 |                                               |
| Label REI | fitur: Waktu (jam, hari, akhir pekan)              | jam, akhir_pekan, hari                                                                                                                   |     0.59  |                                               |
| Label REI | fitur: Kontrol umur unggahan                       | umur_hari                                                                                                                                |     0.47  |                                               |
| Label REI | fitur: Semua fitur                                 | jumlah_kata, jumlah_hashtag, jumlah_mention, ada_pertanyaan, ada_cta, ada_emoji, durasi_video, jam, akhir_pekan, umur_hari, format, hari |     0.773 |                                               |

## 4. Pengujian perangkat lunak

Tes dijalankan: 41, lulus: 40, gagal: 0, error: 0, dilewati: 1 (8.84 dtk)
