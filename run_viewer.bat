@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "ANACONDA_PYW=C:\Users\firel\anaconda3\pythonw.exe"
if exist "%ANACONDA_PYW%" (
    start "" "%ANACONDA_PYW%" main.py
) else (
    start "" pythonw main.py
)
