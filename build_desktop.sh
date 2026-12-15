#!/usr/bin/env bash
# Build the desktop app's Linux packages (.deb, .rpm, AppImage) into dist/.
# Needs Node.js, Rust, Git and Tauri's system libraries; see tools/build_desktop.py.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n "${PYTHON:-}" ]]; then
    python_bin="$PYTHON"
elif [[ -x ./venv/bin/python ]]; then
    python_bin=./venv/bin/python
else
    python_bin=python3
fi
exec "$python_bin" tools/build_desktop.py "$@"
