#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
taskset -c 0-3 $PY experiments/gg/roleid_ptr.py 0 > $L/roleidptr_s0.log 2>&1 & taskset -c 4-7 $PY experiments/gg/roleid_ptr.py 1 > $L/roleidptr_s1.log 2>&1 & wait; tail -n 11 $L/roleidptr_s0.log $L/roleidptr_s1.log; echo ROLEID DONE
