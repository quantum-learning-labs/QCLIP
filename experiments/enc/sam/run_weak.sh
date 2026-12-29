#!/usr/bin/env bash
# run_weak.sh prep | smoke | all
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 ENC_FEATS=/tmp/tlimback_enc/; S=$E/out/enc/sam; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; W="$PY weak.py $S/regs $S/joint"
[ -f $S/weak.pt ] || $W prep || exit 1
export REL=$S/joint/rel.pt
lane() { $W run $1 {C,J}:{0,1,2} && FRESH=$S/fresh_items.json $PY group.py $S/regs $S/weak$1 score true,mix | sed -u "s/^/[weak$1] /"; }
lane 1 & lane 2 & wait; $W marks
