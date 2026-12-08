@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3.12 -m venv --system-site-packages .venv || python -m venv --system-site-packages .venv
    if not exist ".venv\Scripts\python.exe" goto failed
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)
powershell.exe -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri http://localhost:8501/_stcore/health -TimeoutSec 2; if ($r.Content -eq 'ok') { Start-Process http://localhost:8501; exit 0 } } catch {}; exit 1"
if not errorlevel 1 goto end
".venv\Scripts\python.exe" -m streamlit run app.py
goto end
:failed
echo Setup failed. Install Python 3.12 and run this launcher again.
:end
pause
