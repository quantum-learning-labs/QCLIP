#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
( for t in words names geo gg win; do echo "== $t"; $PY experiments/gg/test_$t.py 2>&1 | tail -n 6; done ) & $PY experiments/gg/prior.py; wait; echo TESTW END
