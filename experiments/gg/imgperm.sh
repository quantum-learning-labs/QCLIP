#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1
taskset -c 0-7 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/imgperm.py out/gg/runs/ggp_e30_s0 out/gg/runs/ggp_e30d64_s0 out/gg/runs/gg_e30_s0 out/gg/runs/verb_e30_s0 out/gg/runs/ctx_e30_s0 out/gg/runs/ggp_e30ng_s0 out/gg/runs/gg_e30ng_s0
