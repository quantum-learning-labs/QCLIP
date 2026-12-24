#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
R="rw_e30d64_s0 rw_e30d64_s1 rr_e30d64_s0 rr_e30d64_s1"
$PY experiments/gg/balanced.py gg_e30d64_s0 gg_e30d64_s1 $R > $L/reg_balanced.log 2>&1 &
$PY experiments/gg/board.py text $R > $L/reg_text.log 2>&1 &
wait; $PY experiments/gg/board.py coco $R > $L/reg_coco.log 2>&1 &
$PY experiments/gg/board.py summary > $L/reg_summary.log 2>&1 &
wait; echo EVAL DONE
