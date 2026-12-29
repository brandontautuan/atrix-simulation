#!/usr/bin/env bash
# Start at the simulator repository root with a separate transfer environment.
set -euo pipefail
cd "$(dirname "$0")"
: "${ATRIX_WM:?Set ATRIX_WM to the working-memory checkout with the original caches and results}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python -B -c 'from results import verify_lock;verify_lock()'
python -B run.py prepare
python -B -m pytest -q -p no:cacheprovider test_transfer.py
python -B provenance.py
python -B diagnose.py
python -B coupling.py
python -B gate.py
python -B plots.py
for stage in primary session sensitivity lopo
do
    python -B run.py "$stage"
done
python -B results.py
python -B plots.py
python -B report.py
