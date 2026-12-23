#!/usr/bin/env bash
# ceiling probe (direction, attribute binding on true boxes) + retrieval controls, one pool node
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1
PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs; E=experiments/gg
hostname; free -g | head -2; $PY -c "import torch; x=torch.randn(9,9).cuda(); print('cuda ok', (x@x).sum().item())" || exit 1
( taskset -c 0-7 $PY $E/probe.py prep > $L/probe_prep.log 2>&1 && for s in 0 1; do taskset -c 0-7 $PY $E/probe.py fit $s > $L/probe_fit_s$s.log 2>&1; done ) &
( taskset -c 8-15 $PY $E/ctrl.py gg_e30d64_s0 gg_e30d64_s1 > $L/ctrl.log 2>&1 ) &
wait; echo STAGE1A DONE
