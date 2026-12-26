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
echo   제미나이(Shift+Alt+G) 목차 검토 & 즉시 재조립기
echo   - API 키 없이 무료로 제목 계층(L1/L2/L3) 정리 + 노이즈 제거
echo   - OCR을 다시 돌리지 않고 1~2초 만에 PDF/EPUB/MD 재생성
echo ========================================================
echo.

"%PY%" "%SCRIPT_DIR%local_pipeline.py" --review-toc %*

echo.
pause
