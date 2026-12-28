#!/usr/bin/env bash
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 ENC_FEATS=/tmp/tlimback_enc/; P="/cs/research/pplv/comp_bridge/.venv/bin/python $E/experiments/enc/sam/joint.py $E/out/enc/sam/regs $E/out/enc/sam/joint"
[ -f out/enc/sam/joint/rel.pt ] || $P prep || exit 1
$P run {I,C,J,Jx}:0 {I,C,J,Jx}:1 {I,C,J,Jx}:2 && $P summary
