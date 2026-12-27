#!/usr/bin/env bash
# run_ptr.sh smoke | run <arm:seed>... | summary | all
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8; P="/cs/research/pplv/comp_bridge/.venv/bin/python $E/experiments/enc/sam/ptr.py $E/out/enc/sam/regs $E/out/enc/sam/ptr"
if [ "$1" = all ]; then $P run {det,win,sam,samm}:0 {det,win,sam,samm}:1 {det,win,sam,samm}:2 && $P summary; else exec $P "$@"; fi
