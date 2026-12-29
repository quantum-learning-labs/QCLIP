#!/usr/bin/env bash
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 ENC_FEATS=/tmp/tlimback_enc/ RELWORD=1; S=$E/out/enc/sam; T=/tmp/tlimback_scale; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; W="$PY weak.py $S/regs $S/joint"; export REL=$S/joint/rel.pt
cell() { STEPS=$3 WEAK=$2 WOUT=weak_$1 $W run 1 {C,J}:{0,1,2} && FRESH=$S/fresh_items.json $PY group.py $S/regs $S/weak_$1 score true,mix; }
{ cell Vr $S/weak_rows.pt 3000; cell L2r $T/weak_L2.pt 9000; } > >(sed -u 's/^/[V,L2] /') 2>&1 & cell D2r $T/weak_D2.pt 9000 > >(sed -u 's/^/[D2] /') 2>&1 & wait; $W marks
