@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo  Skin Lesion Segmentation - CLI Demo
echo  Work dir: %CD%
echo ============================================
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv\Scripts\python.exe not found
    pause
    exit /b 1
)

if "%~1"=="" (
    echo [INFO] No path given - running one sample from val set
    echo [INFO] To use your own image: drag it onto this .bat file
    echo.
    ".venv\Scripts\python.exe" src\05_demo_cli.py data\processed\val\images\ISIC_0000000.jpg
) else (
    echo [INFO] Input: %~1
    echo.
    ".venv\Scripts\python.exe" src\05_demo_cli.py "%~1"
)

if not defined WB_NOPAUSE pause
