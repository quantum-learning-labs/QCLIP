#!/usr/bin/env bash
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 ENC_FEATS=/tmp/tlimback_enc_sel/
exec /cs/research/pplv/comp_bridge/.venv/bin/python confirm.py $E/out/enc/sam/regs_sel $E/out/enc/sam/joint confirm
