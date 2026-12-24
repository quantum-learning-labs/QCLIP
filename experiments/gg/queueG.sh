#!/usr/bin/env bash
# queueG.sh <lane>: runs of this lane two at a time.  g1 = captions, geometry roles | g2 = + region text | g3 = g2 with parses v2 | gg / rw seed 2 = third seed of the controls A / B
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
run() { # cores name seed args
  local env=1; [ ${2:0:2} = g3 ] && { env=2; for i in $(seq 90); do [ -f out/gg/G_READY2 ] && break; sleep 10; done; }
  [ -f out/gg/runs/$2_e30d64_s$3/results.json ] || GG_STRUCT=$env taskset -c $1 $PY experiments/gg/gg.py --arm gg --d 64 --epochs 30 --seed $3 --out out/gg/runs/$2_e30d64_s$3 ${@:4} > $L/gg_$2_s$3.log 2>&1; echo "$2 s$3 rc=$?"; }
W="--regions whole"; [ $1 = a ] && { taskset -c 12-23 bash experiments/gg/prepG.sh > $L/gg_prepG.log 2>&1 & }
for i in $(seq 90); do [ -f out/gg/G_READY1 ] && break; sleep 5; done; [ -f out/gg/G_READY1 ] || { echo NOT TESTED; exit 1; }
if [ $1 = a ]; then ( run 0-5 g2 0 --geo $W; run 0-5 g2 2 --geo $W; run 0-5 g3 1 --geo $W ) & ( run 6-11 g1 0 --geo; run 6-11 g3 0 --geo $W; run 6-11 gg 2 ) &
else ( run 0-5 g2 1 --geo $W; run 0-5 g3 2 --geo $W; run 0-5 rw 2 $W ) & ( run 6-11 g1 1 --geo; run 6-11 g1 2 --geo ) & fi
wait; echo LANE END
