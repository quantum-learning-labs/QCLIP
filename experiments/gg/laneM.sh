#!/usr/bin/env bash
# [CPUS=0-7] laneM.sh <model:seed>...   trains the runs one after another, then scores them (board.py text, coco).  Plan reports/2026-12-25_gg_all_directions_plan.md, jobs 2 and 3 (stage 1)
#   c128, c256 = c64 with 128 / 256 numbers | sreg = 64 numbers for names and predicates (both sets) + 64 for modifiers (photo pass only)
#   c64 = one register on both feature sets | pf = GD with word heads of total probability 1.  Everything else is the GD recipe (queueW.sh; GG_STRUCT unset = parses v1)
# Restart with the same arguments after an interruption: finished parts are skipped, training resumes from last.pt.  Two lanes share one GPU: CPUS=0-7 and CPUS=8-15.
# Stop rule: pf runs end if seed 0 is more than 1.0 nat below GD seed 0 after 10 epochs (validation log-likelihood); the reason is written to out/gg/runs/PF_STOPPED.txt
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; unset GG_STRUCT; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY="taskset -c ${CPUS:-0-7} /cs/research/pplv/comp_bridge/.venv/bin/python"; L=/cs/research/pplv/comp_bridge/logs; R=out/gg/runs; O=out/gg/board; STOP=$R/PF_STOPPED.txt; BAD=0

epoch10() { [ -f $1/log.txt ] && awk '/^EPOCH 9 / {print $4; exit}' $1/log.txt; }
stop_rule() {   # true if the pf runs have to stop
  [ -f $STOP ] && return 0
  local gd=$(epoch10 $R/gd_e30d64_s0) pf=$(epoch10 $R/pf_e30d64_s0); [ -n "$gd" ] && [ -n "$pf" ] || return 1
  awk "BEGIN {exit !($gd - ($pf) > 1.0)}" || return 1
  echo "pf stopped $(date -Is): val_ll after 10 epochs, seed 0: pf $pf, GD $gd (limit: 1.0 nat below GD)" | tee $STOP
}
name() { case $1 in c128) echo $1_e30d128_s$2 ;; c256) echo $1_e30d256_s$2 ;; *) echo $1_e30d64_s$2 ;; esac; }
train() {   # model seed
  local run=$(name $1 $2) opt d=64; [ -f $R/$run/results.json ] && { echo "have $run"; return; }
  case $1 in c64) opt="--grid both" ;; c128) opt="--grid both"; d=128 ;; c256) opt="--grid both"; d=256 ;; sreg) opt="--grid both --mreg photo" ;; *) opt="--grid det --proper fail" ;; esac
  [ $1 = pf ] && stop_rule && { echo "skipped $run"; return; }
  $PY experiments/gg/gg.py --arm gg --d $d --epochs 30 --seed $2 --geo --regions whole $opt --out $R/$run >> $L/gg_$1_s$2.log 2>&1 &
  local pid=$!
  if [ $1 = pf ]; then while kill -0 $pid 2> /dev/null; do stop_rule && { kill $pid; break; }; sleep 20; done; fi
  wait $pid; local rc=$?; echo "$run rc=$rc $(date +%H:%M)"; [ $rc = 0 ] || { [ $1 = pf ] && [ -f $STOP ]; } || BAD=1
}
score() {   # model seed
  local run=$(name $1 $2); [ -f $R/$run/results.json ] || { echo "not scored: $run"; return; }
  [ -f $O/text2_$run.pt ] || $PY experiments/gg/board.py text $run || BAD=1
  [ -f $O/ranks_$run.pt ] || $PY experiments/gg/board.py coco $run || BAD=1
}

for x in "$@"; do [[ $x =~ ^(c64|pf|c128|c256|sreg):[0-9]+$ ]] || { echo "unknown run $x"; exit 2; }; done
for x in "$@"; do train ${x%:*} ${x#*:}; done
for x in "$@"; do score ${x%:*} ${x#*:}; done
echo "LANEM $* END bad=$BAD"; exit $BAD
