#!/usr/bin/env bash
# Linux / macOS: ./BaseStation_Interaction2people/jalankan_basestation.sh
# Skrip ini ada di subfolder, jadi pindah ke folder repo (satu tingkat di atas)
cd "$(dirname "$0")/.."
# Aktifkan venv: di dalam folder repo, atau di folder induknya
if [ -f venv/bin/activate ]; then
  source venv/bin/activate
elif [ -f ../venv/bin/activate ]; then
  source ../venv/bin/activate
fi
python -c "import flask, openpyxl, imageio_ffmpeg" 2>/dev/null || python -m pip install -r basestation/requirements_basestation.txt
python basestation/app.py "$@"
