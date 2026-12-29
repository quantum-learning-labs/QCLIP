#!/usr/bin/env bash
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 ENC_FEATS=/tmp/tlimback_enc_sel/; S=$E/out/enc/sam
for k in 3 4; do /cs/research/pplv/comp_bridge/.venv/bin/python loops.py $S/regs $S/joint $k & done; wait
