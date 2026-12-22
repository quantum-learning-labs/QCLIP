#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1
for r in ggp_e30_s0 ggp_e30d64_s0 ggp_e30_s1; do
  taskset -c 0-7 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/diag.py out/gg/runs/$r
  taskset -c 0-7 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/combo.py out/gg/runs/$r out/gg/runs/blind_e30_s${r: -1}
done
