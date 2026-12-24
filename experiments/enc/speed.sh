#!/usr/bin/env bash
# correctness test, then a short speed test for 4 / 11 / 0 trained blocks (nothing is trained for real)
cd /cs/research/pplv/comp_bridge/qclip_wt/enc; export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; X=experiments/enc
$PY $X/test_enc.py ../gg/out/gg/runs/gw_e30d64_s0 || exit 1
for b in 4 11 0; do $PY $X/train.py --limit 12000 --speed 50 --blocks $b --out out/enc/speed_b$b $([ $b = 0 ] && echo --freeze_proj) || echo "blocks $b FAILED"; done; echo SPEED END
