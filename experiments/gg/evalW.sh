#!/usr/bin/env bash
# evalW.sh dir | coco1 | coco2
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
D="gd_e30d64_s0 gd_e30d64_s1 gd_e30d64_s2"; W="gw_e30d64_s0 gw_e30d64_s1 gw_e30d64_s2"
case $1 in
dir) $PY experiments/gg/whole.py $D $W; TOPK=305 $PY experiments/gg/whole.py $W; $PY experiments/gg/board.py text $D $W ;;
coco) $PY experiments/gg/board.py coco $D & $PY experiments/gg/board.py coco $W; wait ;;
esac; echo EVALW $1 END
