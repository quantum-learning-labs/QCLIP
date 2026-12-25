#!/usr/bin/env bash
# All jobs of reports/2026-12-25_gg_all_directions_plan.md on one GPU, three chains side by side; everything finished is skipped on a restart.
#   A mask pointer (27 short runs) | B dials of GD, then lane a | C dials of G2 + table swap, then lane b (F and C64 trainings)
cd /cs/research/pplv/comp_bridge/qclip_wt/gg || exit 1; L=/cs/research/pplv/comp_bridge/logs; T=$(date +%m%d_%H%M); E=experiments/gg
M="GD:0 GD:1 GD:2 G2:0 G2:1 G2:2"; for s in 0 1 2; do for a in R0 R0w R2 C2 R3 R3x R2d R3d C; do M="$M $a:$s"; done; done
( bash $E/mask.sh $M && bash $E/mask.sh summary ) > $L/gg_A_mask_$T.log 2>&1 &
( bash $E/dials.sh gd; CPUS=0-7 bash $E/laneM.sh pf:0 c64:1 pf:2 ) > $L/gg_A_laneA_$T.log 2>&1 &
( bash $E/dials.sh g2 swap; CPUS=8-15 bash $E/laneM.sh c64:0 pf:1 c64:2 ) > $L/gg_A_laneB_$T.log 2>&1 &
wait; bash $E/dials.sh summary > $L/gg_A_dials_$T.log 2>&1; tail -n 3 $L/gg_A_*_$T.log; echo ALLA END
