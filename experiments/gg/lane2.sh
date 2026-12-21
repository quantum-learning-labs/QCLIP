#!/usr/bin/env bash
# GG run(s): bash experiments/gg/lane2.sh <arm> <cpus> <epochs> <tag> <extra gg.py args without spaces, e.g. --d=64, or -> <seed>...  -> out/gg/runs/<arm><tag>_s<seed>
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
arm=$1; cpus=$2; ep=$3; tag=$4; extra=$5; shift 5
[ "$extra" = "-" ] && extra=""
for s in "$@"; do
  [ -f out/gg/runs/${arm}${tag}_s$s/results.json ] && continue
  taskset -c $cpus /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/gg.py --arm $arm --seed $s --epochs $ep $extra --out out/gg/runs/${arm}${tag}_s$s
done
