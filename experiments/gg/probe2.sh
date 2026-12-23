#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1
for s in 0 1 2; do taskset -c 0-7 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/probe.py fit $s > /cs/research/pplv/comp_bridge/logs/probe_fit2_s$s.log 2>&1; done; echo PROBE2 DONE
