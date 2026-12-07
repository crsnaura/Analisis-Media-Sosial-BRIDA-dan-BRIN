# 02 — Arsitektur

Arsitektur berlapis (mirip MVC): **Model/logika** (paket `ig_analytics`) terpisah dari **View** (`viz.py`) dan
**Controller/UI** (`streamlit_app.py`). Logika bisa diuji tanpa Streamlit.

```mermaid
flowchart LR
  CSV[(CSV scraping)] --> D[data.py<br/>load + validasi + clean]
  D --> F[features.py<br/>fitur + REI]
  F --> S[stats.py]
  F --> N[nlp.py<br/>TF-IDF + NMF]
  F --> M[modeling.py]
  S & N & M --> I[insights.py]
  S & N & M & I --> E[evaluation.py]
  E --> UI[streamlit_app.py + viz.py]
  E --> X[export.py / reports]
  T[tests/ + CI] -.menguji.-> D & F & S & N & M
```

## Keputusan desain
| Keputusan | Alasan |
|-----------|--------|
| Aplikasi menghitung langsung dari CSV (bukan membaca Excel hasil jadi) | v1 gagal bila `analysis.py` belum dijalankan; Streamlit Cloud tidak menjalankan skrip pra-proses |
| Hanya kolom yang dibutuhkan dibaca (`usecols`) | CSV punya 1.822 kolom; memori & waktu muat turun drastis |
| Temuan/prioritas dihasilkan dari data | Angka di teks v1 ditulis tangan; tidak ikut berubah bila data berubah |
| `st.cache_data` + tombol untuk model berat | Antarmuka tetap responsif |
| Konfigurasi di `config.py` | Satu sumber kebenaran untuk akun, ambang gate, seed |
| Unit test memakai `unittest` (kompatibel pytest) | Berjalan tanpa dependensi tambahan |
