#!/bin/bash
# PEPO Stage A core arms (wf5, 31 Dec 2026): one per-node queue on ONE pool GPU, run through scripts/run_gpu.sh (see launch_queue.sh / relaunch_after_windows.sh).
# Usage (on the node, from this directory): bash stageA_queue.sh <qA|qB> <out_tag>
# Phases run in order; a phase starts only when the previous one finished every job (a stop, crash or SIGTERM ends the lane).
#   qA: phase 1 cheap  two processes on the GPU, taskset 0-7 / 8-15: D = 1 and cell-control arms (seed 0 of every arm first, then seeds 1, 2)
#       phase 2 D = 2  one process: T2, T2N (= addendum T2N1), T2PS, seed 0 of each first, then seeds 1, 2
#   qB: phase 2 only   one process: T2G, T2S, T2c, seed 0 of each first, then seeds 1, 2
# Not core / not implemented: T2F and family P (after the core); T2N2, T2NR (M4b: N2 needs panoptic piece masks; pepo.py refuses these names).
# Resume: every job checkpoints every 500 steps and on SIGTERM (Mon/Thu Windows switch); relaunching the same queue + tag (new run_name) continues,
# finished jobs (final {arm}_s{seed}.pt present) are skipped without loading data.
set -uo pipefail
Q=${1:?queue}; TAG=${2:?out_tag}
W=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf5; cd $W; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
IN=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf4/inputs; COMB=/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam/rd_wf3/comb.pt
OUT=$W/stageA/$TAG; mkdir -p $OUT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TF32=0 STEPS=9000 BS=256 CKPT_EVERY=500 STOP_EXIT=3 \
       COMB_SRC=/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam GRP=$IN/edges8.pt KEEP=$IN/cells8_keep.pt GATHER=select
for f in $COMB $IN/cells8.pt $GRP $KEEP $COMB_SRC/joint.py; do [[ -f $f ]] || { echo "[queue] missing $f"; exit 1; }; done
source $W/stageA_arms.sh   # defines QA_CHEAP_1, QA_CHEAP_2, QA_D2, QB_D2
case $Q in
    qA) PH1A=$QA_CHEAP_1; PH1B=$QA_CHEAP_2; PH2=$QA_D2 ;;
    qB) PH1A=""; PH1B=""; PH2=$QB_D2 ;;
    *) echo "unknown queue $Q"; exit 2 ;;
esac
echo "[queue] $Q on $(hostname -s) start=$(date -Is) out=$OUT"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; md5sum pepo.py stageA_arms.sh
STOPPED=0; pids=()
for s in TERM USR1 INT; do trap "STOPPED=1; echo \"[queue] got SIG$s at \$(date -Is), forwarding\"; kill -$s \${pids[*]} 2>/dev/null" $s; done
waitall() { local rc=0 p; for p in "${pids[@]}"; do while kill -0 $p 2>/dev/null; do wait $p; done; wait $p || rc=$?; done; pids=(); return $rc; }
stamp=$(date +%Y%m%d_%H%M%S)
if [[ -n $PH1A ]]; then
    echo "[queue] phase 1 (cheap pair) $(date -Is)"
    OMP_NUM_THREADS=8 taskset -c 0-7  $PY pepo.py run $COMB $IN/cells8.pt $OUT $PH1A > $OUT/${Q}_p1a_$stamp.txt 2>&1 & pids+=($!)
    OMP_NUM_THREADS=8 taskset -c 8-15 $PY pepo.py run $COMB $IN/cells8.pt $OUT $PH1B > $OUT/${Q}_p1b_$stamp.txt 2>&1 & pids+=($!)
    waitall; rc=$?
    grep -h "RUN DONE\|RUN STOPPED\|Error\|Traceback" $OUT/${Q}_p1?_$stamp.txt | tail -6
    if (( STOPPED || rc != 0 )); then echo "[queue] phase 1 ended rc=$rc stopped=$STOPPED at $(date -Is): lane ends (relaunch to resume)"; exit $(( rc ? rc : 3 )); fi
fi
echo "[queue] phase 2 (D = 2) $(date -Is)"
OMP_NUM_THREADS=16 taskset -c 0-15 $PY pepo.py run $COMB $IN/cells8.pt $OUT $PH2 > $OUT/${Q}_p2_$stamp.txt 2>&1 & pids+=($!)
waitall; rc=$?
grep -h "RUN DONE\|RUN STOPPED\|Error\|Traceback" $OUT/${Q}_p2_$stamp.txt | tail -4
echo "[queue] end=$(date -Is) rc=$rc stopped=$STOPPED"; exit $rc
