@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "ANACONDA_PY=C:\Users\firel\anaconda3\python.exe"
echo [DentWeb Inspector] 덴트웹 창의 왼쪽 위 컨트롤을 탐색합니다...
echo (테스트 환자를 열어둔 상태에서 실행하면 안전합니다.)
echo.
if exist "%ANACONDA_PY%" (
    "%ANACONDA_PY%" tools\inspect_dentweb.py
) else (
    python tools\inspect_dentweb.py
)
echo.
pause
