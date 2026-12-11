@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================================
echo  Touchless HMI - Cong cu Ghi Bo Test Webcam Doc Lap (Pose + Action OS)
echo ============================================================================
echo  Phim tat: [Space] Quay/Dung  ^|  [Esc] Huy  ^|  [Mui ten] Doi nhan  ^|  [F2] Pose/Action
echo ============================================================================
python -m src.test_recorder_ui
if errorlevel 1 (
    echo.
    echo [LOI] Khong the khoi chay cong cu ghi bo test. Vui long kiem tra Python va webcam.
    pause
)
