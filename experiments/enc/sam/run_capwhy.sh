#!/usr/bin/env bash
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 ENC_FEATS=/tmp/tlimback_enc/; S=$E/out/enc/sam; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; W="$PY weak.py $S/regs $S/joint"; export REL=$S/joint/rel.pt
$PY capwhy.py || exit 1
cell() { WEAK=weak_$1.pt WOUT=weak_$1 $W run 1 {C,J}:{0,1,2} && FRESH=$S/fresh_items.json $PY group.py $S/regs $S/weak_$1 score true,mix; }
cell CG > >(sed -u 's/^/[CG] /') 2>&1 & cell VP > >(sed -u 's/^/[VP] /') 2>&1 & wait; WHY=1 $W marks
