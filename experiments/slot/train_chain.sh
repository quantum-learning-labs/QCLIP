#!/bin/bash
# generic: bash train_chain.sh <tag> "<splits>" <extra slot_svo args...>   -> out/anchor/<tag>_s0_k<k>
export PYTHONPATH=. PYTHONUNBUFFERED=1; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
tag=$1; ks=$2; shift 2
for k in $ks; do
  o=out/anchor/${tag}_s0_k$k; [ -e $o.json ] && continue
  $PY experiments/slot/slot_svo.py --tokens data/svo-probes/processed/svo-probes_maskclip_meantok.pt --data data/svo-probes --split_seed $k --seed $k \
    --L 12 --Lverb 12 --ent crzxx --sel cal --feat both --dump "$@" --out $o || echo "FAILED $o"
done
echo "=== all done $(date -Is)"
