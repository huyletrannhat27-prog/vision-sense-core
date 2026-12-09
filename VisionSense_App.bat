@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [THONG BAO] Chua tim thay moi truong ao venv.
    echo Vui long bam dup chay file "setup.bat" truoc khi mo ung dung!
    pause
    exit /b 1
)

if exist "venv\Scripts\pythonw.exe" (
    start "" "%~dp0venv\Scripts\pythonw.exe" "%~dp0desktop_app.py"
) else (
    start "" "%~dp0venv\Scripts\python.exe" "%~dp0desktop_app.py"
)
