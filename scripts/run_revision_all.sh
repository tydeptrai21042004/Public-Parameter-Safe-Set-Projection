#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export MSSCP_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip install -e .
# Install system dependencies only if browser launch fails.
python -m playwright install chromium
if ! python -c 'from playwright.sync_api import sync_playwright; p=sync_playwright().start(); b=p.chromium.launch(headless=True,args=["--no-sandbox"]); b.close(); p.stop()'; then
    python -m playwright install --with-deps chromium
fi
python scripts/run_revision.py --mode fast --track all --workers auto --time-budget-hours 11 --resume --export-zip "$@"
