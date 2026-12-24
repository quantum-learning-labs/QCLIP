#!/usr/bin/env bash
# build structures from the parsed shards, test, train seed 0
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
for i in $(seq 90); do [ "$(cat $L/gg_parse_[0-7].log | grep -c "PARSE DONE")" = 8 ] && break; sleep 5; done
$PY experiments/gg/regions.py build 8 && $PY experiments/gg/test_region.py && $PY experiments/gg/test_gg.py | tail -2 && $PY experiments/gg/test_excl.py | tail -1 && touch out/gg/reg/READY && bash experiments/gg/train.sh 0
