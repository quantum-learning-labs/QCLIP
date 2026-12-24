#!/bin/bash
I=/cs/research/pplv/comp_bridge/qclip_wt/idt; cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=.:experiments/gg PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
for s in 0 1 2; do /cs/research/pplv/comp_bridge/.venv/bin/python $I/experiments/idt/t2_split.py $I/out/idt/t2_s$s.json $s > /cs/research/pplv/comp_bridge/logs/idt_t2_s$s.log 2>&1 & sleep 5; done; wait; echo "[t2] end $(date -Is)"
