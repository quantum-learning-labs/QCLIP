#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/maskfeat.py; echo MASKFEAT END
