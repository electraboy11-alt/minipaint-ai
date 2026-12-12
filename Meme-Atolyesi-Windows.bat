@echo off
rem Meme Atolyesi: double-click to start. First run sets up Python packages (needs internet).
cd /d "%~dp0backend"
set PY=py -3
%PY% --version >nul 2>&1 || set PY=python
%PY% --version >nul 2>&1 || (
  echo Python bulunamadi. https://www.python.org/downloads/ adresinden kur ^("Add python.exe to PATH" kutusunu isaretle^), sonra tekrar dene.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Ilk kurulum yapiliyor, biraz surebilir...
  %PY% -m venv .venv || (echo Sanal ortam kurulamadi. & pause & exit /b 1)
)
fc /b requirements.txt .venv\installed.txt >nul 2>&1 || (
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt || (echo Paketler kurulamadi. & pause & exit /b 1)
  copy /y requirements.txt .venv\installed.txt >nul
)
rem Every run rewrites the desktop icon so it points at this folder, also after an update.
".venv\Scripts\python.exe" launch.py --install-shortcut && (
  echo.
  echo Masaustundeki "Meme Atolyesi" simgesi bu klasore baglandi. Bundan sonra uygulamayi o simgeden ac.
  echo.
)
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" launch.py --app
) else (
  ".venv\Scripts\python.exe" launch.py --app
  pause
)
