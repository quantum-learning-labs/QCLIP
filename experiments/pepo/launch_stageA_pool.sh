#!/usr/bin/env bash
# Launch one Stage A lane on a pool node through scripts/run_gpu.sh (run on the MSI).  NOT run by the wf4 build.
# Usage: launch_stageA_pool.sh <node> <preset: d2a|d2b|cheap> <out_tag>
# Rules: at most 2 pool nodes (run_gpu.sh enforces it); check the node first with `ssh tails-agent bash ~/check_nodes.sh` (it wins over free_nodes.sh)
# and with cudachk (brent, gadwall, mallard fail CUDA init). One D = 2 lane per GPU; `cheap` packs two processes on one GPU.
# Relaunching the same preset + out_tag resumes (new run_name each time, run_gpu.sh refuses to reuse a log).
set -euo pipefail
(( $# == 3 )) || { sed -n 2,6p "$0"; exit 2; }
NODE=$1 PRESET=$2 TAG=$3
W=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf4
dow=$(date +%u); hr=$(date +%H)
if [[ $dow == 1 || $dow == 4 ]] && (( 10#$hr >= 15 )) && [[ $PRESET != cheap ]]; then
    echo "note: Mon/Thu: the pool switches to Windows ~19:30 and kills runs; a D = 2 seed (3.8 h) started now will be stopped (SIGTERM -> checkpoint) and must be relaunched after 00:10"
fi
run=pepoA_${PRESET}_${TAG}_$(date +%Y%m%d_%H%M%S)
ssh tails-agent bash /cs/research/pplv/comp_bridge/scripts/run_gpu.sh -C $W "$NODE" "$run" bash stageA_pool_lane.sh "$PRESET" "$TAG"
echo "launched $run on $NODE: log comp_bridge/logs/$run.log, outputs $W/stageA/$TAG/ (status: scripts/status.sh)"
