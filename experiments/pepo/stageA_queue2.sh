#!/bin/bash
# PEPO Stage A core arms (wf5 v2, 31 Dec 2026): one per-node queue on ONE pool GPU, run through scripts/run_gpu.sh (launched by relaunch_after_windows.sh).
# Usage (on the node, from this directory): bash stageA_queue2.sh <qA|qB> <out_tag>
# Phases come from stageA_arms2.sh (qA: cheap s0 -> D=2 s0 -> cheap s1,2 -> D=2 s1,2; qB: D=2 T2G/T2S/T2c, seed 0 of each first).
# A phase starts only when the previous one finished every job; a stop (SIGTERM), crash or nonzero exit ends the lane.
# Resume: every job checkpoints every 500 steps and on SIGTERM (Mon/Thu Windows switch); relaunching the same queue + tag (new run_name) continues,
# finished jobs (final {arm}_s{seed}.pt present) are skipped without loading data.  Same env and outputs as v1 (stageA_queue.sh).
set -uo pipefail
Q=${1:?queue}; TAG=${2:?out_tag}
W=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf5; cd $W; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
IN=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf4/inputs; COMB=/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam/rd_wf3/comb.pt
OUT=$W/stageA/$TAG; mkdir -p $OUT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TF32=0 STEPS=9000 BS=256 CKPT_EVERY=500 STOP_EXIT=3 \
       COMB_SRC=/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam GRP=$IN/edges8.pt KEEP=$IN/cells8_keep.pt GATHER=select
for f in $COMB $IN/cells8.pt $GRP $KEEP $COMB_SRC/joint.py; do [[ -f $f ]] || { echo "[queue] missing $f"; exit 1; }; done
source $W/stageA_arms2.sh
case $Q in qA) PH=("${QA_PHASES[@]}") ;; qB) PH=("${QB_PHASES[@]}") ;; *) echo "unknown queue $Q"; exit 2 ;; esac
echo "[queue] $Q on $(hostname -s) start=$(date -Is) out=$OUT"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; md5sum pepo.py stageA_arms2.sh stageA_queue2.sh
STOPPED=0; pids=()
for s in TERM USR1 INT; do trap "STOPPED=1; echo \"[queue] got SIG$s at \$(date -Is), forwarding\"; kill -$s \${pids[*]} 2>/dev/null" $s; done
waitall() { local rc=0 p; for p in "${pids[@]}"; do while kill -0 $p 2>/dev/null; do wait $p; done; wait $p || rc=$?; done; pids=(); return $rc; }
alldone() { local j; for j in $*; do [[ -e $OUT/${j%%:*}_s${j##*:}.pt ]] || return 1; done; return 0; }
stamp=$(date +%Y%m%d_%H%M%S); k=0
for ph in "${PH[@]}"; do
    k=$((k + 1)); IFS='|' read -r kind J1 J2 <<<"$ph"
    if alldone $J1 ${J2:-}; then echo "[queue] phase $k ($kind) already done"; continue; fi
    echo "[queue] phase $k ($kind) start $(date -Is): $J1 ${J2:+| $J2}"
    if [[ $kind == cheap ]]; then
        OMP_NUM_THREADS=8 taskset -c 0-7  $PY pepo.py run $COMB $IN/cells8.pt $OUT $J1 > $OUT/${Q}_ph${k}a_$stamp.txt 2>&1 & pids+=($!)
        OMP_NUM_THREADS=8 taskset -c 8-15 $PY pepo.py run $COMB $IN/cells8.pt $OUT $J2 > $OUT/${Q}_ph${k}b_$stamp.txt 2>&1 & pids+=($!)
    else
        OMP_NUM_THREADS=16 taskset -c 0-15 $PY pepo.py run $COMB $IN/cells8.pt $OUT $J1 > $OUT/${Q}_ph${k}_$stamp.txt 2>&1 & pids+=($!)
    fi
    waitall; rc=$?
    grep -h "RUN DONE\|RUN STOPPED\|Error\|Traceback" $OUT/${Q}_ph${k}*_$stamp.txt | tail -6
    if (( STOPPED || rc != 0 )); then echo "[queue] phase $k ended rc=$rc stopped=$STOPPED at $(date -Is): lane ends (relaunch to resume)"; exit $(( rc ? rc : 3 )); fi
done
echo "[queue] all phases done end=$(date -Is)"
