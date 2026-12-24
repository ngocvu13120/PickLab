@echo off
setlocal enabledelayedexpansion

echo ====================================================================
echo   PickLab v1.0 - Automated Windows Standalone Build & Installer
echo ====================================================================

cd /d "%~dp0"

if not exist ".venv_build\Scripts\python.exe" (
    echo [1/6] Creating isolated build virtual environment (.venv_build)...
    python -m venv .venv_build
    if errorlevel 1 goto :error
)

call .venv_build\Scripts\activate.bat

echo [2/6] Installing clean production dependencies (requirements_build.txt)...
python -m pip install --upgrade pip
pip install -r requirements_build.txt
if errorlevel 1 goto :error

echo [3/6] Generating PickLab icons and preparing offline AI models...
python scripts\generate_icons.py
if errorlevel 1 goto :error
python scripts\prepare_models.py
if errorlevel 1 goto :error

echo [4/6] Building standalone Windows app with PyInstaller (--onedir)...
pyinstaller --clean --noconfirm PickLab.spec
if errorlevel 1 goto :error

if not exist "release" mkdir release

echo [5/6] Creating Portable ZIP (release\PickLab_ver1.0.2_Windows_Portable.zip)...
powershell -NoProfile -Command "Compress-Archive -Path 'dist\PickLab\*' -DestinationPath 'release\PickLab_ver1.0.2_Windows_Portable.zip' -Force"
if errorlevel 1 goto :error

echo [6/6] Building Windows Installer with Inno Setup (ISCC.exe)...
set "ISCC="
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"

if "%ISCC%"=="" (
    echo [WARN] Inno Setup 6 (ISCC.exe) not found!
    echo        Install from https://jrsoftware.org/isinfo.php to build PickLab_ver1.0.2_Setup.exe.
    echo        Portable ZIP is already ready at: release\PickLab_ver1.0.2_Windows_Portable.zip
    goto :done
)

"%ISCC%" installer_windows.iss
if errorlevel 1 goto :error

echo Compressing Installer into release\PickLab_ver1.0.2_Windows.zip...
powershell -NoProfile -Command "Compress-Archive -Path 'release\PickLab_ver1.0.2_Setup.exe' -DestinationPath 'release\PickLab_ver1.0.2_Windows.zip' -Force"
if errorlevel 1 goto :error

:done
echo.
echo ====================================================================
echo   BUILD SUCCESSFUL! Output files in .\release\
echo   - release\PickLab_ver1.0.2_Setup.exe
echo   - release\PickLab_ver1.0.2_Windows.zip
echo   - release\PickLab_ver1.0.2_Windows_Portable.zip
echo ====================================================================
exit /b 0

:error
echo.
echo [FAILED] Build stopped with error code %errorlevel%.
exit /b %errorlevel%
