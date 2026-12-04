@echo off
rem Meme Atolyesi: sets up the AI to run on this computer (NVIDIA graphics card if there is one).
rem Downloads about 15-20 GB once. Needs internet only during this setup.
cd /d "%~dp0backend"
if not exist ".venv\Scripts\python.exe" (
  echo Once Meme-Atolyesi-Windows.bat dosyasini bir kez calistir, sonra bunu tekrar ac.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" setup_local_ai.py %*
echo.
pause
