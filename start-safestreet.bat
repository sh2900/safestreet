@echo off
rem Starts the whole SafeStreet app. Each part opens in its own window; close a window to stop it.
cd /d "%~dp0"

set MISSING=
findstr /r /c:"^ADMIN_EMAIL=." backend\.env >nul 2>&1 || set MISSING=1
findstr /r /c:"^ADMIN_PASSWORD=." backend\.env >nul 2>&1 || set MISSING=1
if defined MISSING (
  echo Choose your dashboard login: fill in ADMIN_EMAIL and ADMIN_PASSWORD,
  echo then save and close Notepad. The app starts after that.
  notepad backend\.env
)

start "SafeStreet model"     /d "%~dp0model"   cmd /k py -3.10 app.py
start "SafeStreet backend"   /d "%~dp0backend" cmd /k node server.js
start "SafeStreet dashboard" /d "%~dp0web"     cmd /k npm start
start "SafeStreet phone app" /d "%~dp0app"     cmd /k npx expo start --web
