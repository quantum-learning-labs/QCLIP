#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1
PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs; E=experiments/gg
taskset -c 0-7 $PY $E/probe.py prep > $L/probe_prep2.log 2>&1 && for s in 0 1; do taskset -c 0-7 $PY $E/probe.py fit $s > $L/probe_fit_s$s.log 2>&1; done; echo PROBE DONE
