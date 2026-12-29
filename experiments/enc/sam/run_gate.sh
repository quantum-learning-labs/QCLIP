E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; S=$E/out/enc/sam; export DEV=cpu PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ENC_FEATS=/tmp/tlimback_enc/ REL=$S/joint/rel.pt OMP_NUM_THREADS=5; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
for d in weak_VA weak1 joint; do $PY group.py $S/regs $S/$d score sam,snap,true > >(sed -u "s/^/[$d] /") 2>&1 & done; wait
