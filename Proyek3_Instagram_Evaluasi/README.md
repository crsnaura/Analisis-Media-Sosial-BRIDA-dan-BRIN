# Proyek 3 — Evaluasi Analisis Instagram BRIN dan BRIDA

Aplikasi Streamlit untuk memperkuat evaluasi model topik TF-IDF + NMF pada data 300 unggahan Instagram dari BRIDA Kota Surabaya, BRIDA Provinsi Jawa Timur, dan BRIN.

## Fitur tambahan
- Membandingkan jumlah topik K=4, 5, 6, dan 7.
- Menghitung coherence berbasis Normalized Pointwise Mutual Information (NPMI) dari ko-kemunculan unigram.
- Menghitung topic diversity dari 10 kata kunci teratas setiap topik.
- Menampilkan reconstruction error sebagai ukuran rekonstruksi matriks.
- Menampilkan kata kunci dan contoh caption dengan skor dominansi tertinggi.
- Menyediakan lembar validasi manual: label, skor kesesuaian 1–5, dan catatan; hasil dapat diunduh sebagai CSV.

## Struktur folder
```text
Proyek3_Instagram_Evaluasi/
├── app.py
├── requirements.txt
├── README.md
└── data/
    ├── data_instagram_bersih.csv
    └── Hasil_Analisis_Instagram_BRIN_BRIDA.xlsx
```

## Menjalankan di VS Code
1. Buka folder proyek ini di VS Code.
2. Buat virtual environment:
   - Windows: `py -m venv .venv`
   - Aktifkan: `.venv\\Scripts\\activate`
3. Instal pustaka: `pip install -r requirements.txt`
4. Jalankan: `streamlit run app.py`
5. Buka alamat lokal yang muncul di terminal.

## Catatan interpretasi
- Tidak menggunakan accuracy karena NMF adalah pemodelan topik tanpa label kelas acuan.
- Coherence dan diversity dipakai sebagai indikator pendukung, bukan penentu tunggal kualitas topik.
- Validasi manual tetap diperlukan untuk memastikan topik bermakna dan label sesuai dengan contoh caption.
- Model dievaluasi ulang dari kolom `caption_bersih`; hasil model baru bisa berbeda dari ID topik di workbook awal karena NMF dilatih ulang dengan konfigurasi tetap.
- Workbook dan CSV bersih disertakan agar aplikasi dapat langsung dijalankan tanpa mengubah lokasi file.
