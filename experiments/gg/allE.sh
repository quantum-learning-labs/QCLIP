#!/usr/bin/env bash
# C256 (plan, section "C256"): 3 seeds in two lanes, dials, comparison with C128 and with the word list (512 / 1024 / 2048)
cd /cs/research/pplv/comp_bridge/qclip_wt/gg || exit 1; E=experiments/gg; L=/cs/research/pplv/comp_bridge/logs; T=$(date +%m%d_%H%M); unset GG_STRUCT
export PYTHONPATH=. PYTHONUNBUFFERED=1; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
CPUS=0-7 bash $E/laneM.sh c256:0 c256:2 > $L/gg_E_laneA_$T.log 2>&1 &
CPUS=8-15 bash $E/laneM.sh c256:1 > $L/gg_E_laneB_$T.log 2>&1 &
wait; tail -n 4 $L/gg_E_*_$T.log
bash $E/dials.sh c256 && $PY $E/dials.py both all; $PY $E/bow3.py; CUDA_VISIBLE_DEVICES= $PY $E/cmpM.py; echo ALLE END
