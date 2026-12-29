#!/usr/bin/env bash
# run_scale.sh smoke | all
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 ENC_FEATS=/tmp/tlimback_enc/; S=$E/out/enc/sam; T=/tmp/tlimback_scale; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; W="$PY weak.py $S/regs $S/joint"; export REL=$S/joint/rel.pt
[ "$1" = smoke ] && exec $PY scale.py feat 600
[ -f $T/feat.pt ] || $PY scale.py feat || exit 1
[ -f $T/weak_L2.pt ] || $PY scale.py cells || exit 1
cell() { STEPS=$2 WEAK=$T/weak_$1.pt WOUT=weak_$1 $W run 1 {C,J}:{0,1,2} && FRESH=$S/fresh_items.json $PY group.py $S/regs $S/weak_$1 score true,mix; }
{ cell D1 3000; cell L2 9000; } > >(sed -u 's/^/[D1,L2] /') 2>&1 & cell D2 9000 > >(sed -u 's/^/[D2] /') 2>&1 & wait; SCALE=1 $W marks
