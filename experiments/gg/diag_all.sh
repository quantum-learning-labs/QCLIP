#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for r in "$@"; do taskset -c 4-11 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/diag.py out/gg/runs/$r; done
