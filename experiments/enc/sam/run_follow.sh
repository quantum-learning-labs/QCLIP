#!/usr/bin/env bash
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 ENC_FEATS=/tmp/tlimback_enc/; P=/cs/research/pplv/comp_bridge/.venv/bin/python
$P experiments/enc/sam/audit.py $E/out/enc/sam/audit; cd experiments/enc/sam && $P curve.py $E/out/enc/sam/regs $E/out/enc/sam/encptr none
