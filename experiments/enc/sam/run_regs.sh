#!/usr/bin/env bash
# run_regs.sh [limit]: SAM regions of the pointer test (restart = continue)
cd /cs/research/pplv/comp_bridge/qclip_wt/enc; S=$PWD/out/enc/sam; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_HOME=$S/hf
exec /cs/research/pplv/comp_bridge/.venv/bin/python experiments/enc/sam/regs.py $S/regs $S "$@"
