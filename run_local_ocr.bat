@echo off
chcp 65001 >nul
setlocal
set "SCRIPT_DIR=%~dp0"
set "PY=%SCRIPT_DIR%.venv\Scripts\python.exe"

if not exist "%PY%" (
    echo [오류] 가상환경(.venv)을 찾을 수 없습니다: %PY%
    pause
    exit /b 1
)

echo ========================================================
echo   Local Parallel Book OCR (OpenVINO + RapidOCR Korean)
echo   - PDF 파일을 이 아이콘 위에 드래그하거나
echo   - 더블클릭해서 파일 선택 창으로 실행하세요
echo ========================================================
echo.

"%PY%" "%SCRIPT_DIR%local_pipeline.py" %*

echo.
pause
