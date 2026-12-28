#!/usr/bin/env bash
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 ENC_FEATS=/tmp/tlimback_enc_sel/; S=$E/out/enc/sam; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
[ -f $S/fresh_items.json ] || $PY fresh_items.py $S/fresh_items.json $S/audit_pairs || exit 1
export FRESH=$S/fresh_items.json; [ -f $S/group_fresh.pt ] || $PY group.py $S/regs $S/joint prep || exit 1
$PY group.py $S/regs $S/joint score true,mix
