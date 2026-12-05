@echo off
chcp 65001 >nul
title AI MAGIC EDITOR — Local AI Studio
cd /d "%~dp0"

echo ============================================================
echo              AI MAGIC EDITOR — Dang khoi dong...
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] Chua tim thay moi truong ao (.venv). Dang tao moi truong Python...
    python -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong tim thay Python trong PATH. Vui long cai dat Python 3.10+ va thu lai.
        pause
        exit /b 1
    )
    echo [2/2] Dang cai dat cac thu vien can thiet (chi chay 1 lan dau)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 (
        echo [LOI] Cai dat thu vien that bai. Kiem tra ket noi mang va thu lai.
        pause
        exit /b 1
    )
) else (
    ".venv\Scripts\python.exe" -c "import importlib.util, sys; mods=('streamlit','streamlit_drawable_canvas','pymupdf','cv2','google.genai','PIL'); sys.exit(0 if all(importlib.util.find_spec(m) for m in mods) else 1)" >nul 2>&1
    if errorlevel 1 (
        echo Dang bo sung cac thu vien con thieu tu requirements.txt...
        ".venv\Scripts\pip.exe" install -r requirements.txt
        if errorlevel 1 (
            echo [LOI] Cai dat thu vien that bai.
            pause
            exit /b 1
        )
    )
)

echo.
echo [OK] Dang mo AI MAGIC EDITOR tai http://localhost:8501 ...
echo (De dung ung dung, nhan Ctrl+C hoac dong cua so nay.)
echo.

".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8501 --server.headless false --browser.gatherUsageStats false

if errorlevel 1 (
    echo.
    echo [LOI] Ung dung dung dot ngot.
    pause
)
