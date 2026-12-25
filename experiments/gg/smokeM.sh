#!/usr/bin/env bash
# smokeM.sh train | lane | board | whole <tag> ...: short checks of the C64 and F runs; everything is written to the node's own disk (/tmp/tlimback_ggM_$2), nothing under out/
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; unset GG_STRUCT; export PYTHONPATH=.:experiments/gg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
PY=/cs/research/pplv/comp_bridge/.venv/bin/python; T=/tmp/tlimback_ggM_$2; mkdir -p $T/board $T/runs
if [ $1 = train ]; then   # both models together on one GPU
  A="--arm gg --d 64 --epochs ${3:-10} --seed 0 --geo --regions whole --smoke"
  taskset -c 0-7 $PY experiments/gg/gg.py $A --grid both --out $T/runs/c64 > $T/c64.txt 2>&1 & a=$!
  taskset -c 8-15 $PY experiments/gg/gg.py $A --grid det --proper fail --out $T/runs/pf > $T/pf.txt 2>&1 & b=$!
  while kill -0 $a 2> /dev/null || kill -0 $b 2> /dev/null; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits; sleep 2; done | sort | awk -F, '{if ($2 > m[$1]) m[$1] = $2} END {for (p in m) print "peak MiB of process", p, m[p]}'
  wait $a; echo c64 $a rc=$?; wait $b; echo pf $b rc=$?; cut -c1-1500 $T/c64.txt; cut -c1-1500 $T/pf.txt
elif [ $1 = lane ]; then  # laneM.sh with --smoke data and moved folders: the stop rule must end pf (smoke runs are > 1 nat below GD); scoring is skipped
  cp -r out/gg/runs/gd_e30d64_s0 $T/runs/; touch $T/board/{text2,ranks}_c64_e30d64_s0.pt
  sed "s#R=out/gg/runs; O=out/gg/board#R=$T/runs; O=$T/board#; s#L=/cs[^;]*;#L=$T;#; s#--epochs 30#--epochs 14 --smoke#; s#sleep 20#sleep 2#" experiments/gg/laneM.sh > $T/laneM.sh; time bash $T/laneM.sh c64:0 pf:0 pf:1; echo "rc=$?"; time bash $T/laneM.sh c64:0 pf:0 pf:1; grep -c EPOCH $T/runs/*/log.txt; tail -n 3 $T/gg_pf_s0.log
else                      # board.py / whole.py with the output and run folders moved
  ln -sf $PWD/out/gg/board/bank*.pt $T/board/; ln -sfn $PWD/out/gg/runs/gd_e30d64_s0 $T/runs/gd_e30d64_s0
  sed "s#OUT = 'out/gg/board/'; R = 'out/gg/runs/'#OUT = '$T/board/'; R = '$T/runs/'#" experiments/gg/board.py > $T/board.py; sed "s#out/gg/runs/#$T/runs/#; s#out/gg/probe/whole_#$T/whole_#" experiments/gg/whole.py > $T/whole.py
  time taskset -c 0-7 $PY $T/$1.py "${@:3}"; ls -la $T/board $T
fi; echo SMOKEM END
