@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo   VisionSense AI - Cai dat moi truong (Setup)
echo ========================================================
echo.

where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [LOI] Khong tim thay Python tren he thong.
    echo Vui long cai dat Python 3.10+ va chon "Add Python to PATH".
    pause
    exit /b 1
)

if not exist "venv\Scripts\python.exe" (
    echo [1/3] Dang tao moi truong ao venv...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [LOI] Khong the tao moi truong ao venv.
        pause
        exit /b 1
    )
) else (
    echo [1/3] Moi truong ao venv da ton tai, bo qua buoc tao moi.
)

echo [2/3] Dang cap nhat pip...
"venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/3] Dang cai dat cac thu vien tu requirements.txt...
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo.
    echo [LOI] Cai dat thu vien that bai. Vui long kiem tra ket noi mang.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo   CAI DAT HOAN TAT!
echo   Hay bam dup vao file "VisionSense_App.bat" de mo App.
echo ========================================================
pause
