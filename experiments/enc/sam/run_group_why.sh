#!/usr/bin/env bash
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_HOME=$E/out/enc/sam/hf ENC_FEATS=/tmp/tlimback_enc_sel/
P="/cs/research/pplv/comp_bridge/.venv/bin/python group.py $E/out/enc/sam/regs $E/out/enc/sam/joint"
[ -f $E/out/enc/sam/group.pt ] || $P prep || exit 1
$P score snap,mix,sam
