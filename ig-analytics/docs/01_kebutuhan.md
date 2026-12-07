# 01 — Analisis Kebutuhan (Requirements)

> Dokumen ini memetakan proyek ke siklus pengembangan **CRISP-DM** (untuk sisi data) dan **Agile/Scrum** (untuk sisi
> perangkat lunak). Sesuaikan istilah bila dosen memakai kerangka lain (Waterfall, RUP, dsb.) — isinya tetap bisa dipakai.

## Pemangku kepentingan
Pengelola media sosial BRIDA/BRIN (pengguna utama), tim analitik (pengguna lanjutan), dosen/penilai.

## User story (backlog)
| ID | Sebagai … | Saya ingin … | Kriteria penerimaan | Modul | Sprint |
|----|-----------|--------------|---------------------|-------|--------|
| US1 | analis | memuat CSV scraping dan melihat kualitas datanya | Quality gate tampil; likes −1 dianggap hilang | data.py | 1 |
| US2 | analis | membandingkan akun berskala berbeda secara adil | Ada metrik relatif (REI); terbukti lewat studi ablasi | features.py, modeling.py | 1 |
| US3 | pengelola | tahu format mana yang berbeda engagement-nya | Uji signifikansi + ukuran efek + koreksi Holm | stats.py | 2 |
| US4 | editor | melihat tema caption dan memberi nama topik | Topik otomatis, contoh caption, label bisa diedit | nlp.py | 2 |
| US5 | analis | tahu seberapa andal model prediksi | CV berulang, baseline, hold-out temporal, uji permutasi | modeling.py | 3 |
| US6 | dosen | melihat bukti evaluasi sistem | Tab Evaluasi: data, NLP, model, tes, SUS | evaluation.py, sus.py | 3 |
| US7 | pengelola | rekomendasi yang terkait bukti | Temuan/prioritas/aksi dihasilkan dari angka data | insights.py | 3 |
| US8 | analis | mengunduh hasil | CSV terfilter + Excel lengkap | export.py | 3 |

## Kebutuhan non-fungsional
- **Reprodusibilitas**: seed tetap (`RANDOM_STATE=42`), versi pustaka di `requirements.txt`.
- **Kinerja**: analisis inti < 30 dtk; evaluasi model ±20 dtk (cache).
- **Kegunaan**: dashboard satu halaman bertab; target SUS ≥ 68.
- **Keandalan**: skema CSV divalidasi, pesan error jelas, tidak crash pada data kecil.
- **Etika/kepatuhan**: hanya data publik hasil scraping yang diberikan; tidak ada analisis sentimen tanpa data komentar.

## Pemetaan CRISP-DM
Business understanding (US1–US8) → Data understanding (`data.quality_report`) → Data preparation (`data.clean`, `features`)
→ Modeling (`stats`, `nlp`, `modeling`) → Evaluation (`evaluation`, tab Evaluasi) → Deployment (Streamlit Cloud, CI).
