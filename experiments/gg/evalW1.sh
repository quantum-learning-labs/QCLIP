#!/usr/bin/env bash
# window runs first (gd seed 0 still training): direction, exact-sum check, text choice; retrieval beside it
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
W="gw_e30d64_s0 gw_e30d64_s1 gw_e30d64_s2"
$PY experiments/gg/board.py coco $W > $L/gw_coco.log 2>&1 &
$PY experiments/gg/whole.py $W; TOPK=305 $PY experiments/gg/whole.py $W; echo WHOLE1 END; $PY experiments/gg/board.py text $W; echo TEXT1 END; wait; cat $L/gw_coco.log; echo EVALW1 END
