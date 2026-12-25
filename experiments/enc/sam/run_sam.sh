#!/usr/bin/env bash
# run_sam.sh <huge|base>: regions, then coverage (pool node)
cd /cs/research/pplv/comp_bridge/qclip_wt/enc; S=$PWD/out/enc/sam; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_HOME=$S/hf; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
$PY experiments/enc/sam/sam.py $S $1 && $PY experiments/enc/sam/cover.py $S $1
