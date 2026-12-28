#!/usr/bin/env bash
# run_encptr.sh all: F, P, T (learning rate on held-out), summary
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 ENC_FEATS=/tmp/tlimback_enc/ PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P="/cs/research/pplv/comp_bridge/.venv/bin/python $E/experiments/enc/sam/encptr.py $E/out/enc/sam/regs $E/out/enc/sam/encptr"
$P run F:0 F:1 F:2 P:0 P:1 P:2 && $P run T1e-5:0 T5e-5:0 T2e-4:0 && $P summary
