PROYEK 3 — ANALISIS MEDIA SOSIAL INSTAGRAM BRIN & BRIDA
======================================================

ISI PAKET
- data/raw/ : dataset CSV hasil scraping yang digunakan.
- analysis.py : menjalankan audit, EDA, NLP, sintesis, prioritas masalah, dan rekomendasi.
- app.py : dashboard interaktif Streamlit.
- requirements.txt : library Python yang diperlukan.
- JALANKAN_DASHBOARD.bat : cara paling mudah menjalankan di Windows.
- Hasil_Analisis_Instagram_BRIN_BRIDA.xlsx : hasil seluruh tahapan dalam satu workbook.
- outputs/ : tabel hasil antara dalam format CSV dan ringkasan JSON.

CARA MENJALANKAN (WINDOWS)
1. Ekstrak ZIP ke satu folder di komputer. Jangan menjalankan file langsung dari dalam ZIP.
2. Pastikan Python 3.10 atau lebih baru sudah terpasang dan opsi Add Python to PATH aktif.
3. Pastikan komputer terhubung internet saat pertama kali memasang library.
4. Buka folder hasil ekstrak.
5. Klik dua kali JALANKAN_DASHBOARD.bat.
6. Tunggu proses instalasi library dan analisis selesai. Browser akan membuka dashboard Streamlit.
7. Workbook Excel akan tersedia di folder utama dengan nama:
   Hasil_Analisis_Instagram_BRIN_BRIDA.xlsx

CARA MANUAL (ALTERNATIF)
Buka Command Prompt pada folder proyek, lalu jalankan:
  python -m pip install -r requirements.txt
  python analysis.py
  python -m streamlit run app.py

URUTAN 6 TAHAP ANALISIS
1. Audit dan pemahaman data: sumber, jumlah data, akun, periode, kelengkapan, dan batasan.
2. EDA: statistik deskriptif, ketersediaan metrik, format, waktu unggah, dan hashtag.
3. NLP: pembersihan caption, TF-IDF unigram/bigram, dan pemodelan topik NMF.
4. Sintesis: rangkuman pola yang benar-benar didukung dataset.
5. Pemecahan masalah: prioritas masalah, bukti, kemungkinan akar penyebab, dan validasi.
6. Rekomendasi: usulan tindakan, penanggung jawab, waktu, KPI, dan evaluasi.

CATATAN METODOLOGIS PENTING
- Unit analisis adalah unggahan, bukan pengguna/audiens.
- Akun ditentukan dari inputUrl, bukan ownerUsername.
- Nilai likesCount = -1 diperlakukan sebagai data tidak tersedia (missing), bukan nol.
- Total likes + komentar hanya dihitung jika likes tersedia. Jangan menyamakan data hilang dengan nol.
- Jumlah followers tidak tersedia; engagement rate berbasis followers tidak dihitung.
- Dataset tidak berisi teks seluruh komentar. Tidak dilakukan analisis sentimen audiens.
- NLP dilakukan terhadap caption menggunakan TF-IDF dan NMF. Topik otomatis wajib divalidasi dengan membaca contoh caption.
- Sampel berisi 100 unggahan per akun, tetapi periode tanggal berbeda. Perbandingan lintas akun perlu kehati-hatian.
- Hasil observasional tidak membuktikan sebab-akibat. Rekomendasi adalah usulan dan perlu dikonfirmasi instansi.

STRUKTUR WORKBOOK EXCEL
- Ringkasan Laporan
- Tahap 1 - Audit
- Tahap 2 - EDA
- Tahap 3 - NLP
- Tahap 4 - Sintesis
- Tahap 5 - Pemecahan
- Tahap 6 - Rekomendasi
- Batasan Analisis
- Data Bersih + NLP

Jika hanya ingin membaca hasil, buka file Excel. Dashboard tidak wajib dibuka untuk membaca hasil.
