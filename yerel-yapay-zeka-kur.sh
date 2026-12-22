#!/usr/bin/env bash
# Meme Atölyesi: sets up the AI to run on this computer. Downloads about 15-20 GB once.
cd "$(dirname "$0")/backend" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "Önce meme-atolyesi.sh dosyasını bir kez çalıştır, sonra bunu tekrar aç."
  read -r -p "Kapatmak için Enter'a bas." _
  exit 1
fi
.venv/bin/python setup_local_ai.py "$@"
read -r -p "Kapatmak için Enter'a bas." _
