@echo off
cd /d "%~dp0"
echo =============================================
echo PROYEK 3 - ANALISIS INSTAGRAM BRIN DAN BRIDA
echo =============================================
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo Python belum terpasang atau belum masuk PATH.
  echo Instal Python 3.10 atau lebih baru, lalu jalankan file ini kembali.
  pause
  exit /b 1
)
echo [1/3] Memasang atau memeriksa library...
python -m pip install -r requirements.txt
if errorlevel 1 goto error
echo.
echo [2/3] Menjalankan analisis dan membuat workbook Excel...
python analysis.py
if errorlevel 1 goto error
echo.
echo [3/3] Membuka dashboard di browser...
python -m streamlit run app.py
if errorlevel 1 goto error
pause
exit /b 0
:error
echo.
echo Ada proses yang gagal. Periksa pesan error di atas.
pause
exit /b 1
