#!/usr/bin/env bash
# The trainings of jobs 2 and 3 (F and C64, 3 seeds each) on one GPU, two lanes; finished parts are skipped on a restart
cd /cs/research/pplv/comp_bridge/qclip_wt/gg || exit 1; L=/cs/research/pplv/comp_bridge/logs; T=$(date +%m%d_%H%M); E=experiments/gg
CPUS=0-7 bash $E/laneM.sh pf:0 c64:1 pf:2 > $L/gg_B_laneA_$T.log 2>&1 &
CPUS=8-15 bash $E/laneM.sh c64:0 pf:1 c64:2 > $L/gg_B_laneB_$T.log 2>&1 &
wait; tail -n 3 $L/gg_B_*_$T.log; echo ALLB END
