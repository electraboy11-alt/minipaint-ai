"""Starts the app on this computer and opens it in the browser.

The desktop launchers (Meme-Atolyesi-*.bat/.command/.sh) run this after setting up .venv.
If the app is already running, it only opens the browser.
"""

from __future__ import annotations

import os
import shutil
import socket
import sys
import threading
import time
import webbrowser

HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", "8787"))
URL = f"http://localhost:{PORT}/meme.html"
HERE = os.path.dirname(os.path.abspath(__file__))


def port_open() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((HOST, PORT)) == 0


def ensure_env() -> None:
    env = os.path.join(HERE, ".env")
    if not os.path.exists(env):
        shutil.copyfile(os.path.join(HERE, ".env.example"), env)
        print(f"\n{env} oluşturuldu. Yapay zekâ için içine OPENAI_API_KEY=... satırını yaz ve uygulamayı yeniden başlat.")
        print("Meme yazısı anahtar olmadan da çalışır.\n")


def open_when_ready() -> None:
    for _ in range(100):
        if port_open():
            webbrowser.open(URL)
            return
        time.sleep(0.1)
    print(f"Sunucu açılmadı; tarayıcıda elle aç: {URL}")


def main() -> None:
    os.chdir(HERE)
    if port_open():
        print(f"Uygulama zaten çalışıyor: {URL}")
        webbrowser.open(URL)
        return
    ensure_env()
    import uvicorn

    threading.Thread(target=open_when_ready, daemon=True).start()
    print(f"Meme Atölyesi çalışıyor: {URL}")
    print("Kapatmak için bu pencereyi kapat (ya da Ctrl+C).")
    sys.path.insert(0, HERE)
    uvicorn.run("app:app", host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
