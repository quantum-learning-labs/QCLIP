#!/usr/bin/env bash
# queueN.sh a|b: two registers (names read content, roles read position; region text, 30 epochs, d 64).  hc = B/32 crops + detector boxes (= G2 + the split) | hd = photo-pass regions, detector boxes | hw = + windows
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
if [ $1 = a ]; then rm -f out/gg/N_READY; $PY experiments/gg/test_names.py && $PY experiments/gg/test_win.py | tail -1 && $PY experiments/gg/test_geo.py | tail -1 && $PY experiments/gg/test_gg.py | tail -1 && $PY experiments/gg/cell.py && [ -f out/gg/grid/cell.pt ] && touch out/gg/N_READY; fi
[ $1 = b ] && sleep 45; for i in $(seq 60); do [ -f out/gg/N_READY ] && break; sleep 5; done; [ -f out/gg/N_READY ] || { echo NOT TESTED; exit 1; }
run() { local g=""; [ -n "$4" ] && g="--grid $4"; [ -f out/gg/runs/$2_e30d64_s$3/results.json ] || taskset -c $1 $PY experiments/gg/gg.py --arm gg --d 64 --epochs 30 --seed $3 --geo --names content --regions whole $g --out out/gg/runs/$2_e30d64_s$3 > $L/gg_$2_s$3.log 2>&1; echo "$2 s$3 rc=$?"; }
case $1 in
a) ( run 0-7 hc 0; run 0-7 hc 2 ) & ( run 8-15 hc 1; run 8-15 hd 2 det ) & wait ;;
b) run 0-7 hd 0 det & run 8-15 hd 1 det & wait ;;
w1) run 0-7 hw 0 win & run 8-15 hw 1 win & wait ;;
w2) run 0-7 hw 2 win ;;
esac; echo LANE END
