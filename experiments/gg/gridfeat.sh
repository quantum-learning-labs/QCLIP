#!/usr/bin/env bash
# gridfeat.sh basis | <k>: basis once, then eval + train shard k of 2
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 NW=18; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; set -e
if [ $1 = 0 ]; then [ -f out/gg/grid/basis.pt ] || $PY experiments/gg/gridfeat.py basis; else for i in $(seq 120); do [ -f out/gg/grid/basis.pt ] && break; sleep 5; done; fi
$PY experiments/gg/gridfeat.py eval $1 2; $PY experiments/gg/gridfeat.py train $1 2; echo GRID SHARD $1 END
