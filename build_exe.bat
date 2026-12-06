@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "CONDA=C:\Users\firel\anaconda3"
set "PY=%CONDA%\python.exe"
if not exist "%PY%" set "PY=python"
set "OUT=%~dp0dist"
set "WORK=%LOCALAPPDATA%\DentImageViewer\pyinstaller"
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%WORK%" mkdir "%WORK%"
"%PY%" -m PyInstaller --noconfirm --windowed --onedir --name Hanseoul --distpath "%OUT%" --workpath "%WORK%" --specpath "%WORK%" --exclude-module scipy --exclude-module pymysql --exclude-module numba --exclude-module matplotlib --exclude-module tkinter --exclude-module pandas --exclude-module IPython --exclude-module jupyter --exclude-module jupyterlab --exclude-module notebook --exclude-module sphinx --exclude-module dask --exclude-module distributed --exclude-module pyarrow --exclude-module pytest --exclude-module bokeh --exclude-module sqlalchemy --exclude-module numexpr --hidden-import pydicom --hidden-import pylibjpeg --hidden-import libjpeg --hidden-import imagecodecs._jpegsof3 --hidden-import cv2 --add-binary "%CONDA%\Library\bin\libexpat.dll;." --add-data "%~dp0config.example.json;." main.py
if errorlevel 1 exit /b 1
echo.
echo Built: %OUT%\Hanseoul\Hanseoul.exe
echo Copy that folder to a chair PC. config.json sits next to the exe.
