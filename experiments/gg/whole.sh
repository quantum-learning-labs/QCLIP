#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
R=""; for p in "$@"; do for s in 0 1 2; do R="$R ${p}_e30d64_s$s"; done; done; $PY experiments/gg/whole.py $R; echo WHOLE END
