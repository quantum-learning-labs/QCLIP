#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1
PY=/cs/research/pplv/comp_bridge/.venv/bin/python
L=/cs/research/pplv/comp_bridge/logs
i=0
for p in point2 fuse; do taskset -c $((i*8))-$((i*8+7)) $PY experiments/gg/audit.py $p > $L/gg_audit_$p.log 2>&1 & i=$((i+1)); done
wait
