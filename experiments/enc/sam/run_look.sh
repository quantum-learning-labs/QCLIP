E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ENC_FEATS=/tmp/tlimback_enc/; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
$PY cover2.py & (cd $E && $PY experiments/enc/sam/fresh_items2.py $E/out/enc/sam/fresh2_items.json) & wait
