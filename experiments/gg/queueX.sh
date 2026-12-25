#!/usr/bin/env bash
# queueX.sh a|b: B/16-crop control (gc) -> pick the better B/16 features on validation likelihood -> words-first on them (wc: crops, wd: photo pass) -> scores.  Two nodes, plan reports/2026-12-25_gg_words_first_plan.md
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs; Q=out/gg/crop16
wait_for() { for i in $(seq 720); do ls $(dirname $1) > /dev/null; [ -f $1 ] && return 0; sleep 10; done; echo "TIMEOUT $1"; exit 1; }
run() { local c=$1 n=$2 s=$3; shift 3; [ -f out/gg/runs/${n}_e30d64_s$s/results.json ] || taskset -c $c $PY experiments/gg/gg.py --arm gg --d 64 --epochs 30 --seed $s --geo --regions whole "$@" --out out/gg/runs/${n}_e30d64_s$s > $L/gg_${n}_s$s.log 2>&1; echo "$n s$s rc=$? $(date +%H:%M)"; }
if [ $1 = a ]; then
  for f in train_0of2 train_1of2 eval_0of2 eval_1of2; do wait_for $Q/$f.pt; done; sleep 20
  [ -f $Q/basis.pt ] || $PY experiments/gg/cropfeat.py basis 2 || exit 1; [ -f out/gg/board/bank_crop.pt ] || $PY experiments/gg/board.py cache_crop || exit 1; touch $Q/READY
  run 0-7 gc 0 --grid crop & run 8-15 gc 2 --grid crop & wait
else wait_for $Q/READY; run 0-7 gc 1 --grid crop; fi
for s in 0 1 2; do wait_for out/gg/runs/gc_e30d64_s$s/results.json; done; sleep 10
B=$($PY -c "import json; f=lambda p: sum(json.load(open(f'out/gg/runs/{p}_e30d64_s{s}/results.json'))['val_ll'] for s in range(3))/3; a,b=f('gc'),f('gd'); import sys; print('validation log-likelihood: crops %.3f photo pass %.3f' % (a,b), file=sys.stderr); print('crop' if a>b else 'det')"); W=$([ $B = crop ] && echo wc || echo wd); echo "base $B -> $W"
if [ $1 = a ]; then run 0-7 $W 0 --grid $B --words & run 8-15 $W 2 --grid $B --words & wait; wait_for out/gg/runs/${W}_e30d64_s1/results.json; sleep 10; bash experiments/gg/evalN.sh dir gc $W; bash experiments/gg/evalN.sh coco $W
else run 0-7 $W 1 --grid $B --words; for s in 0 2; do wait_for out/gg/runs/${W}_e30d64_s$s/results.json; done; sleep 10; bash experiments/gg/evalN.sh text gc $W; bash experiments/gg/evalN.sh coco gc; fi; echo QUEUEX $1 END
