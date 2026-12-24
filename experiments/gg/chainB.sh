#!/usr/bin/env bash
# word-bag control on the same text once the data is ready, beside training seed 1
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; for i in $(seq 120); do [ -f out/gg/reg/READY ] && break; sleep 10; done; [ -f out/gg/reg/READY ] || { echo NOT READY; exit 1; }
bash experiments/gg/train.sh 1 & BOWREG=1 PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 taskset -c 12-15 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/ctrl.py > /cs/research/pplv/comp_bridge/logs/gg_bowreg.log 2>&1
PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 taskset -c 12-15 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/board.py text clip blind_e30_s0 blind_e30_s1 blind_e30_s2 blind_e30_s3 gg_e30d64_s0 gg_e30d64_s1 gg_e30_s0 gg_e30_s1 gg_e30_s2 gg_e30_s3 verb_e30_s0 verb_e30_s1 gg_e30ng_s0 gg_e30ng_s1 ggp_e30_s0 ggp_e30_s1 ggp_e30_s2 ggp_e30_s3 ggp_e30d64_s0 ggp_e30d64_s1 > /cs/research/pplv/comp_bridge/logs/gg_rescore.log 2>&1
wait; echo CHAIN B DONE
