#!/usr/bin/env bash
# direction test for the window runs + regression check of the chunked script on two finished crop runs (scores must equal the stored ones)
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
W="gw_e30d64_s0 gw_e30d64_s1 gw_e30d64_s2"; [ -f out/gg/runs/gd_e30d64_s0/results.json ] && W="gd_e30d64_s0 gd_e30d64_s1 gd_e30d64_s2 $W"
$PY experiments/gg/whole.py g2_e30d64_s0 rw_e30d64_s0
$PY - <<'P'
import json; a=json.load(open('out/gg/probe/whole_gg_e30d64_s0.json')); b=json.load(open('out/gg/probe/whole_g2_e30d64_s0.json')); print('REGRESSION', all(a['W'][k]==b['W'][k] for k in b['W']), {k: sum(x!=y for x,y in zip(a['W'][k],b['W'][k])) for k in b['W']})
P
$PY experiments/gg/whole.py $W; TOPK=305 $PY experiments/gg/whole.py gw_e30d64_s0 gw_e30d64_s1 gw_e30d64_s2; echo WHOLE2 END
