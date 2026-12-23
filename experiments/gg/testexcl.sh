#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
$PY experiments/gg/test_excl.py && $PY experiments/gg/test_gg.py; echo TEST DONE
