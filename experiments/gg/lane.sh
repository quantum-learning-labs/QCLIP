#!/usr/bin/env bash
# GG phase 2 run(s): bash experiments/gg/lane.sh <arm> <cpus> <epochs> <seed>...
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
arm=$1; cpus=$2; ep=$3; shift 3
for s in "$@"; do
  taskset -c $cpus /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/gg.py --arm $arm --seed $s --epochs $ep --out out/gg/runs/${arm}_s$s
done
