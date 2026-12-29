# run_fresh2.sh <U|Um>: the fresh photos, once (CPU)
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; S=$E/out/enc/sam; export DEV=cpu PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ENC_FEATS=/tmp/tlimback_enc/ REL=$S/joint/rel.pt OMP_NUM_THREADS=4 FRESH=$S/fresh2_items.json GDATA=_fresh2.pt; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
for d in comb_$1 comb_${1/U/V} weak_D2 weak1 joint; do $PY group.py $S/regs $S/$d score sam,mix,true > >(grep -E 'items|Error' | sed -u "s/^/[$d] /") 2>&1 & done; wait; $PY comb_marks.py fresh $1
