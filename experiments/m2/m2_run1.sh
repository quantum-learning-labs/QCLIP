#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6; P="taskset -c 0-7 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/m2/m2_scenes.py"; L=/cs/research/pplv/comp_bridge/logs/m2_run1.log
$P test > $L 2>&1 && $P need 16 "1,16;2,8;3,5;4,4" 0.5,0.8,1.1,1.5 1000 need16 >> $L 2>&1 && $P sign 16 "1,16;2,8;4,4" 1.1 200 sign16 >> $L 2>&1
