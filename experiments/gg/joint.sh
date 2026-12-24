#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
$PY experiments/gg/joint.py feat && $PY experiments/gg/joint.py fit; echo JOINT END
