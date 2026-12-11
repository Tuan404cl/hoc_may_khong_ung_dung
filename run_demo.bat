@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================================
echo  Touchless HMI Virtual Mouse ^& 5 ML Models - Pinned Debug UI
echo ============================================================================
echo  Phim tat: [1]KNN  [2]DT  [3]NB  [4]LR  [5]SVM  ^|  [d]Dry-Run  [q]Thoat
echo ============================================================================
python -m src.virtual_mouse --model svm --dry-run
if errorlevel 1 (
    echo.
    echo [LOI] Khong the khoi chay ung dung. Vui long kiem tra Python va thu vien.
    pause
)
