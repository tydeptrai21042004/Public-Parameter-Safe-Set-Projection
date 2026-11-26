#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
python -m pip install -e .
if ! command -v chromium >/dev/null && [[ -z "${CHROMIUM_PATH:-}" ]]; then
    python -m playwright install chromium
fi
python scripts/run_revision.py --track prepare --download
python scripts/run_revision.py --track all --methods all --resume
python scripts/run_revision.py --track diagnostics --methods primary --resume
python scripts/run_revision.py --track detection --methods all --resume
python scripts/run_revision.py --track baseline-validation --methods new
python scripts/run_revision.py --track ablation --max-hosts 12 --resume
python scripts/run_revision.py --track hyperparameters --resume
python scripts/report_revision.py revision_results
