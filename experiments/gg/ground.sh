#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1
taskset -c 0-7 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/ground.py out/gg/ground_e10_s01.json "" gg,verb,bil,ctx 0,1 ""
