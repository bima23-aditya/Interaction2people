@echo off
title BASE STATION - Hutan Kampus UNESA
rem Skrip ini ada di subfolder BaseStation_Interaction2people\, jadi pindah ke folder repo (satu tingkat di atas)
cd /d "%~dp0.."
rem Aktifkan venv: di dalam folder repo, atau di folder induknya
if exist venv\Scripts\activate.bat (
  call venv\Scripts\activate.bat
) else if exist ..\venv\Scripts\activate.bat (
  call ..\venv\Scripts\activate.bat
)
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
