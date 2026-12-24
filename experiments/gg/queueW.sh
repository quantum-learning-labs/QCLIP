#!/usr/bin/env bash
# queueW.sh a|b: gd = photo-pass states on detector boxes, gw = + 291 sliding windows (both: region text, position roles, 30 epochs, d 64)
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
run() { [ -f out/gg/runs/$2_e30d64_s$3/results.json ] || taskset -c $1 $PY experiments/gg/gg.py --arm gg --d 64 --epochs 30 --seed $3 --geo --regions whole --grid $4 --out out/gg/runs/$2_e30d64_s$3 > $L/gg_$2_s$3.log 2>&1; echo "$2 s$3 rc=$?"; }
if [ $1 = a ]; then run 0-7 gw 0 win & run 8-15 gw 1 win & wait; run 0-7 gd 0 det
else run 0-7 gw 2 win & ( run 8-15 gd 1 det; run 8-15 gd 2 det ) & wait; fi; echo LANE END
