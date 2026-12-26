#!/usr/bin/env bash
# follow-up of job 2 (plan, section "Follow-up of job 2"): test, word-list baseline with C64's inputs, S and C128 x 3 seeds in two lanes, then dials and marks
cd /cs/research/pplv/comp_bridge/qclip_wt/gg || exit 1; E=experiments/gg; L=/cs/research/pplv/comp_bridge/logs; T=$(date +%m%d_%H%M); unset GG_STRUCT
export PYTHONPATH=. PYTHONUNBUFFERED=1; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
$PY $E/test_sreg.py || { echo "ALLD: test failed, nothing launched"; exit 1; }
( taskset -c 16-23 $PY $E/bow2.py > $L/gg_D_bow2_$T.log 2>&1 ) &
CPUS=0-7 bash $E/laneM.sh sreg:0 c128:1 sreg:2 > $L/gg_D_laneA_$T.log 2>&1 &
CPUS=8-15 bash $E/laneM.sh c128:0 sreg:1 c128:2 > $L/gg_D_laneB_$T.log 2>&1 &
wait; tail -n 5 $L/gg_D_*_$T.log
bash $E/dials.sh sreg & bash $E/dials.sh c128 & wait
$PY $E/dials.py both all; CUDA_VISIBLE_DEVICES= $PY $E/cmpM.py; echo ALLD END
