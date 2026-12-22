#!/usr/bin/env bash
# wait for >= <MB> free GPU memory, then run lane2.sh with the remaining args. bash experiments/gg/retry.sh <MB> <lane2 args...>
need=$1; shift
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$free" -ge "$need" ] && break; sleep 120
done
echo "start $(date -u) free=$free"
bash experiments/gg/lane2.sh "$@"
