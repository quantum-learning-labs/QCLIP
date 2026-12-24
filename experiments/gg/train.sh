#!/usr/bin/env bash
# train.sh <seed>: arm B (region text on the whole image) and arm C (region text on the reduced scene), same seed, sharing one GPU
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
taskset -c 0-5 $PY experiments/gg/gg.py --arm gg --d 64 --epochs 30 --seed $1 --regions whole --out out/gg/runs/rw_e30d64_s$1 > $L/gg_rw_s$1.log 2>&1 &
taskset -c 6-11 $PY experiments/gg/gg.py --arm gg --d 64 --epochs 30 --seed $1 --regions reduced --out out/gg/runs/rr_e30d64_s$1 > $L/gg_rr_s$1.log 2>&1 &
wait; echo TRAIN DONE $1
