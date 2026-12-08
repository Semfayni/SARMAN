#!/bin/bash
# SARMAN launcher for macOS.
# Open Terminal, type "bash " (with a space), drag this file into the window, press Enter.
# The first run installs packages (internet needed, about 5-10 minutes). Later runs start in seconds.

cd "$(dirname "$0")" || exit 1
PORT=8501
URL="http://localhost:$PORT"
HEALTH="http://127.0.0.1:$PORT/_stcore/health"

pause() { echo; read -r -p "Press Enter to close..." _; }

if curl -fsS --max-time 2 "$HEALTH" >/dev/null 2>&1; then
  echo "SARMAN is already running: $URL"
  open "$URL"
  exit 0
fi

find_python() {
  for c in python3.12 python3.13 python3.11 \
           /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
           /opt/homebrew/bin/python3.12 /usr/local/bin/python3.12 python3; do
    if command -v "$c" >/dev/null 2>&1; then
      v=$("$c" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null) || continue
      case "$v" in 3.11|3.12|3.13) echo "$c"; return 0 ;; esac
    fi
  done
  return 1
}

if [ ! -x .venv/bin/python ] || [ ! -f .venv/.sarman_ready ]; then
  PY=$(find_python) || {
    echo "Python 3.12 is required and was not found."
    echo "Install it from python.org (macOS installer), then run this script again."
    open "https://www.python.org/downloads/release/python-31210/"
    pause; exit 1; }
  ARCH=$("$PY" -c 'import platform; print(platform.machine())')
  echo "Setting up SARMAN with $("$PY" --version 2>&1) on $ARCH. This takes a few minutes..."
  rm -rf .venv
  "$PY" -m venv .venv || { echo "Could not create the virtual environment."; pause; exit 1; }
  .venv/bin/python -m pip install --upgrade pip
  if [ "$ARCH" = "arm64" ]; then
    .venv/bin/python -m pip install -r requirements-mac.txt
  else
    # Intel Macs: TensorFlow 2.16.2 is the last release with macOS Intel builds (needs Python 3.12 or older).
    .venv/bin/python -m pip install "tensorflow==2.16.2" "numpy<2" "keras==3.11.3" -r requirements.txt
  fi || { echo; echo "Package installation failed. Check the internet connection and run again."; pause; exit 1; }
  touch .venv/.sarman_ready
fi

echo
echo "Starting SARMAN at $URL"
echo "Keep this window open during the demo. Press Ctrl+C to stop."
(
  for _ in $(seq 1 120); do
    sleep 1
    if curl -fsS --max-time 2 "$HEALTH" >/dev/null 2>&1; then open "$URL"; break; fi
  done
) &
exec .venv/bin/python -m streamlit run app.py --server.headless true --server.port "$PORT"
