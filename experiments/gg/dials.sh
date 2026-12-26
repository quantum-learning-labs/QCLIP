#!/usr/bin/env bash
# dials.sh <part>...   parts, in order: test | cache | gd | g2 | swap | summary | proper (after the pf runs) | c64, then both (after the c64 runs)
# e.g. two processes on one GPU: "dials.sh gd" and "dials.sh g2 swap", then "dials.sh summary".  Finished files are skipped.
cd /cs/research/pplv/comp_bridge/qclip_wt/gg || exit 1
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/cs/research/pplv/comp_bridge/.venv/bin/python; E=experiments/gg
cache() { [ -f out/gg/dials/val.pt ] || flock /tmp/tlimback_dials.lock $PY $E/dials.py cache; }
for part in "$@"; do
  case $part in
    test) cache && $PY $E/test_dials.py ;;
    cache) cache ;;
    gd|g2|c64|c128|c256|sreg) cache && $PY $E/dials.py run $part ;;
    swap|summary|proper|both) $PY $E/dials.py $part ;;
    *) echo "unknown part $part"; exit 2 ;;
  esac || { echo "DIALS.SH $part FAILED"; exit 1; }
done
echo "DIALS.SH $* END"
