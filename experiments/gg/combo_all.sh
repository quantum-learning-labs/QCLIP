#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 1; do for a in gg verb bil; do taskset -c 16-19 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/combo.py out/gg/runs/${a}_s$s out/gg/runs/blind_s$s; done; done
