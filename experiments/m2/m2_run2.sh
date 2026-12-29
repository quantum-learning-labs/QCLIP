#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4; P="/cs/research/pplv/comp_bridge/.venv/bin/python experiments/m2/m2_scenes.py"; L=/cs/research/pplv/comp_bridge/logs
taskset -c 0-7 $P need 25 "2,12;3,8;4,6;5,5" 1.5,2.0 500 need25 1000,10000,100000 > $L/m2_run2a.log 2>&1 &
taskset -c 8-15 $P need 36 "6,6" 1.5,1.75,2.0,2.5 300 need36 1000,10000,100000,400000 > $L/m2_run2b.log 2>&1; taskset -c 8-15 $P need 64 "8,8" 1.75,2.0,2.5 150 need64 1000,10000,100000,400000 >> $L/m2_run2b.log 2>&1; wait
