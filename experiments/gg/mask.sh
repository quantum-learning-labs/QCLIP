#!/usr/bin/env bash
# Mask pointer on one pool GPU: mask.sh <arm:seed>...   (arms R0 R0w R2 R2d R3 R3x R3d C C2, and GD G2 = scoring only).
#   other commands:                mask.sh smoke [batches] | summary | final | test
# Restart with the same arguments: finished features, items, models and results are skipped.
cd /cs/research/pplv/comp_bridge/qclip_wt/gg || exit 1
export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/cs/research/pplv/comp_bridge/.venv/bin/python
case "${1:-}" in
    smoke|summary|final) exec $PY experiments/gg/mask.py "$@" ;;
    test) CUDA_VISIBLE_DEVICES= exec $PY experiments/gg/test_mask.py ;;
esac
[ -f /tmp/tlimback_gg28/DONE ] || $PY experiments/gg/maskfeat.py || exit 1
$PY experiments/gg/mask.py items || exit 1
$PY experiments/gg/mask.py run "$@" || exit 1
echo MASK END
