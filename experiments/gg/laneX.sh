#!/usr/bin/env bash
# laneX.sh <k> <a|b>: half k of the crop features, then the training queue; stops if the features fail
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; Q=out/gg/crop16
for s in eval train; do [ -f $Q/${s}_$1of2.pt ] || $PY experiments/gg/cropfeat.py $s $1 2 || { echo "FEATURES FAILED $s"; exit 1; }; done
bash experiments/gg/queueX.sh $2; echo LANEX $1 END
