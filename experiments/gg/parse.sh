#!/usr/bin/env bash
# parse.sh <first shard> <last shard> <n shards>
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false BOBCAT_PATH=/cs/research/pplv/comp_bridge/bobcat PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for k in $(seq $1 $2); do /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/regions.py parse $k $3 > /cs/research/pplv/comp_bridge/logs/gg_parse_$k.log 2>&1 & done; wait; echo PARSE SH DONE
