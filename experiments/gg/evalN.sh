#!/usr/bin/env bash
# evalN.sh dir|text|coco <prefix>...: finished runs of the given arms
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
w=$1; shift; for p in "$@"; do R=""; for s in 0 1 2; do [ -f out/gg/runs/${p}_e30d64_s$s/results.json ] && R="$R ${p}_e30d64_s$s"; done; [ -z "$R" ] && continue
case $w in dir) $PY experiments/gg/whole.py $R ;; text|coco) $PY experiments/gg/board.py $w $R ;; esac; done; echo EVALN $w END
