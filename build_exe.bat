@echo off
setlocal

echo ============================================
echo  VRC Atlas Reanimator - Build EXE
echo ============================================
echo.

cd /d "%~dp0"

if exist venv (
    if not exist venv\Scripts\activate.bat (
        echo [1/4] Found an incomplete or broken virtual environment, removing it...
        rmdir /s /q venv
    )
)

if not exist venv (
    echo [1/4] Creating virtual environment...
    python -m venv venv
    if errorlevel 1 goto :error
    if not exist venv\Scripts\activate.bat (
        echo.
        echo venv was created but venv\Scripts\activate.bat is still missing.
        echo This usually means the "python" on PATH is not a normal desktop
        echo Python install - for example it points to the Microsoft Store
        echo stub, or a restricted/embeddable build.
        echo Install Python from python.org, make sure "Add python.exe to PATH"
        echo is checked during install, then re-run this script.
        goto :error
    )
) else (
    echo [1/4] Virtual environment already exists, skipping creation.
)

echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 goto :error

echo [3/4] Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 goto :error
pip install pyinstaller
if errorlevel 1 goto :error

echo [4/4] Building VRCAtlasReanimator.exe with PyInstaller...
echo If this fails with "Access is denied", make sure VRCAtlasReanimator.exe
echo is not currently running, then run this script again.
pyinstaller VRCAtlasReanimator.spec
if errorlevel 1 goto :error

echo.
echo ============================================
echo  Build complete!
echo  Output: dist\VRCAtlasReanimator.exe
echo ============================================
goto :end

:error
echo.
echo ============================================
echo  Build FAILED. See the error above.
echo ============================================

:end
pause
