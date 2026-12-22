#!/usr/bin/env bash
# Meme Atölyesi: start the app (macOS / Linux). First run sets up Python packages (needs internet).
set -e
cd "$(dirname "$0")/backend"
PY="$(command -v python3 || command -v python || true)"
if [ -z "$PY" ]; then
  echo "Python 3 bulunamadı. https://www.python.org/downloads/ adresinden kur, sonra tekrar dene."
  read -r -p "Kapatmak için Enter'a bas." _
  exit 1
fi
if [ ! -x .venv/bin/python ]; then
  echo "İlk kurulum yapılıyor, biraz sürebilir..."
  "$PY" -m venv .venv
fi
if ! cmp -s requirements.txt .venv/installed.txt; then
  .venv/bin/python -m pip install --disable-pip-version-check -q -r requirements.txt
  cp requirements.txt .venv/installed.txt
fi
# Every run rewrites the desktop icon so it points at this folder, also after an update.
if .venv/bin/python launch.py --install-shortcut; then
  echo "Masaüstündeki \"Meme Atölyesi\" simgesi bu klasöre bağlandı."
fi
exec .venv/bin/python launch.py --app
