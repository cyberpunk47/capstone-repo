@echo off
REM Double-click this file to install the packages and run the project on Windows.
cd /d "%~dp0"
set PYTHONUTF8=1
where py >nul 2>nul && (set PY=py) || (set PY=python)
%PY% --version >nul 2>nul || (echo Python not found. Install Python 3.9+ from python.org and tick "Add python.exe to PATH". & pause & exit /b 1)

echo Installing the packages (one time)...
%PY% -m pip install -q -r requirements.txt

:menu
echo.
echo  1  Quick check (5-10 min, small sample - proves the setup works)
echo  2  Main run (about 50 min - rewrites results\ and figures\)
echo  3  Verify the results are genuine (about 10 min)
echo  4  Rebuild the tables only (seconds)
echo  5  Open FINAL_RESULTS.docx
echo  0  Exit
set /p CHOICE=Choose 0-5: 
if "%CHOICE%"=="1" %PY% run_all.py --check
if "%CHOICE%"=="2" %PY% run_all.py
if "%CHOICE%"=="3" %PY% run_all.py --verify
if "%CHOICE%"=="4" %PY% code\show_results.py
if "%CHOICE%"=="5" start "" "results\FINAL_RESULTS.docx"
if "%CHOICE%"=="0" exit /b 0
goto menu
