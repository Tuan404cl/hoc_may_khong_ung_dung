@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "BASE_PY="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "BASE_PY=py -3"
    goto :found_base_py
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 (
    set "BASE_PY=python"
    goto :found_base_py
)

echo [LOI] Khong tim thay Python 3.10+ tren may nay.
echo Vui long tai va cai dat Python tai https://www.python.org/downloads/ (nho tick "Add Python to PATH").
pause
exit /b 1

:found_base_py
set "RUN_PY="
if exist ".venv\Scripts\python.exe" (
    set "RUN_PY=.venv\Scripts\python.exe"
    if exist ".venv\.runtime_ready_v2" goto :launch_app
    echo [Setup] Dang hoan tat cai dat thu vien chay nhanh vao .venv...
    ".venv\Scripts\python.exe" -m pip install --prefer-binary -r "requirements-runtime.txt"
    if errorlevel 1 goto :setup_failed
    echo ok>".venv\.runtime_ready_v2"
    goto :launch_app
)

%BASE_PY% -c "import cv2, mediapipe, pyautogui, screen_brightness_control, numpy, sklearn, PIL, tkinter, pandas, onnxruntime" >nul 2>&1
if not errorlevel 1 (
    set "RUN_PY=%BASE_PY%"
    goto :launch_app
)

echo [Setup] Lan dau khoi chay: dang tao moi truong .venv va cai thu vien cot loi...
%BASE_PY% -m venv ".venv"
if errorlevel 1 goto :setup_failed
set "RUN_PY=.venv\Scripts\python.exe"
"%RUN_PY%" -m pip install --prefer-binary -r "requirements-runtime.txt"
if errorlevel 1 goto :setup_failed
echo ok>".venv\.runtime_ready_v2"

:launch_app
echo ============================================================================
echo  Touchless HMI Virtual Mouse ^& 5 ML Models - Pinned Debug UI
echo ============================================================================
echo  Phim tat: [1]KNN  [2]DT  [3]NB  [4]LR  [5]SVM  ^|  [d]Dry-Run  [q]Thoat
echo ============================================================================
if "%~1"=="" (
    %RUN_PY% -m src.virtual_mouse --model lr --dry-run
) else (
    %RUN_PY% -m src.virtual_mouse %*
)
if errorlevel 1 (
    echo.
    echo [LOI] Khong the khoi chay ung dung. Vui long kiem tra Python va webcam.
    pause
    exit /b 1
)
exit /b 0

:setup_failed
echo.
echo [LOI] Cai dat thu vien that bai. Vui long kiem tra ket noi mang va thu lai.
pause
exit /b 1
