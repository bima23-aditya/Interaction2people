@echo off
title BASE STATION - Hutan Kampus UNESA
cd /d "%~dp0"
if exist venv\Scripts\activate.bat call venv\Scripts\activate.bat
python -c "import flask, openpyxl, imageio_ffmpeg" 2>nul || (
  echo Memasang paket tambahan Base Station...
  python -m pip install -r basestation\requirements_basestation.txt
)
echo.
echo  Jangan tutup jendela ini selama Base Station dipakai.
echo  Untuk mematikan dengan aman: tekan Ctrl+C di jendela ini.
echo.
python basestation\app.py %*
pause
