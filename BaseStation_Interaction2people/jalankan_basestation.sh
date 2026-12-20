#!/usr/bin/env bash
# Linux / macOS: ./jalankan_basestation.sh
cd "$(dirname "$0")"
[ -f venv/bin/activate ] && source venv/bin/activate
python -c "import flask, openpyxl, imageio_ffmpeg" 2>/dev/null || python -m pip install -r basestation/requirements_basestation.txt
python basestation/app.py "$@"
