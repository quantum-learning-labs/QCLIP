#!/usr/bin/env bash
# tests + parses v2
set -o pipefail
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
$PY experiments/gg/test_geo.py && $PY experiments/gg/test_gg.py | tail -2 && touch out/gg/G_READY1
GG_STRUCT=2 $PY experiments/gg/regions.py build 8 & $PY experiments/gg/struct2.py; wait; [ -f out/gg/struct2.pkl ] && [ -f out/gg/reg/regions2.pkl ] && touch out/gg/G_READY2; echo PREP END
