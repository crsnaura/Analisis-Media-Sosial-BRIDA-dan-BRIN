# 06 — Deploy ke Streamlit Community Cloud

1. Buat repo GitHub dan unggah **seluruh isi folder ini** (termasuk `data/raw/*.csv` ±4 MB dan `reports/test_summary.json`).
   ```bash
   git init && git add . && git commit -m "Proyek 3 v2"
   git branch -M main && git remote add origin <URL-repo> && git push -u origin main
   ```
2. Buka share.streamlit.io → **New app** → pilih repo, branch `main`, *Main file path* = `streamlit_app.py`.
3. *Advanced settings* → Python 3.11 atau 3.12. Klik **Deploy**. Streamlit membaca `requirements.txt` otomatis.
4. Pertama kali dibuka ±10–20 dtk (instal + cache). Bila ada error `ModuleNotFoundError`, cek `requirements.txt`.

**Catatan**
- Data publik hasil scraping di repo publik: pastikan sesuai izin dosen/instansi; bila ragu gunakan repo *private* atau
  hapus CSV dan biarkan pengguna mengunggah dari sidebar.
- Jalankan lokal `streamlit run streamlit_app.py` dan `pytest` sebelum push.
- Alternatif: `docker build -t ig-analytics . && docker run -p 8501:8501 ig-analytics`.
