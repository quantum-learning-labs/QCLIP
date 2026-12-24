#!/bin/bash
# T2 seeds lost to GPU memory (three seeds + rescoring shared one card); logs of the first try are kept. Then the two lost SugarCrepe rescorings, one at a time.
R=/cs/research/pplv/comp_bridge; I=$R/qclip_wt/idt
( cd $R/qclip_wt/gg; export PYTHONPATH=.:experiments/gg PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  for s in 0 1 2; do [ -s $I/out/idt/t2_s$s.json ] && continue; $R/.venv/bin/python $I/experiments/idt/t2_split.py $I/out/idt/t2_s$s.json $s > $R/logs/idt_t2b_s$s.log 2>&1 & sleep 5; done; wait )
source <(sed '/^( for r in/,$d' $R/jobs/u0/resc.sh)
for r in tn_u0_r_s0 tn_u01_s2b_s0; do [ -s $C/$r/benchmark_best_u0_sc_order.json ] || one $r 0-15; done; echo "[t2b] end $(date -Is)"
