#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
$PY experiments/gg/dinofeat.py && OMP_NUM_THREADS=8 $PY experiments/gg/point2.py; echo DINO END
