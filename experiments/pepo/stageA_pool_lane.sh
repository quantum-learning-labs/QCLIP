#!/bin/bash
# PEPO Stage A on ONE pool GPU (run through scripts/run_gpu.sh, see launch_stageA_pool.sh; NOT launched by the wf4 build).
# Usage (on the node, from this directory): bash stageA_pool_lane.sh <preset> <out_tag>
# Presets: d2a / d2b    one D = 2 process per GPU (GPU-bound, 94-100% util), its jobs run one after another (3.8 h per seed in fp32)
#          cheap        two processes on one GPU, pinned to P-core halves (taskset 0-7 / 8-15): D = 1 and cell-control arms (11-21 min per seed)
# Resume: every job checkpoints every 500 steps and on SIGTERM (the Mon/Thu evening Windows switch). Relaunch the SAME preset and out_tag
# (with a new run_name) and each process continues where it stopped; finished jobs are skipped.
set -uo pipefail
PRESET=${1:?preset}; TAG=${2:?out_tag}
W=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf4; cd $W; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
IN=$W/inputs; COMB=/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam/rd_wf3/comb.pt; CELLS=$IN/cells8.pt; GRPF=$IN/edges8.pt
OUT=$W/stageA/$TAG; mkdir -p $OUT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TF32=0 STEPS=9000 CKPT_EVERY=500 \
       COMB_SRC=/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam GRP=$GRPF
for f in $COMB $CELLS $GRPF $COMB_SRC/joint.py; do [[ -f $f ]] || { echo "[lane] missing $f (stage it first: stage_pool_data.sh)"; exit 1; }; done

# Core arms implemented in pepo.py (addendum 31 Dec sec. 4). T2N = the addendum's T2N1 (role-transpose negative).
# NOT implemented yet, so not listed: T2PS, T2N2, T2NR (M4a/M4b controls); T2F and family P come after the core (approval 31 Dec).
case $PRESET in
    d2a)   A="T2:0 T2:1 T2:2 T2N:0 T2N:1 T2N:2 T2c:0 T2c:1";  B="" ;;
    d2b)   A="T2G:0 T2G:1 T2G:2 T2S:0 T2S:1 T2S:2 T2c:2";      B="" ;;
    cheap) A="T1g:0 T1g:1 T1g:2 T1:0 T1:1 T1:2 JCn:0 JCn:1 JCn:2"; B="JCtn:0 JCtn:1 JCtn:2 JCCtn:0 JCCtn:1 JCCtn:2 JCCn:0 JCCn:1 JCCn:2" ;;
    *) echo "unknown preset $PRESET"; exit 2 ;;
esac
echo "[lane] $PRESET on $(hostname -s) start=$(date -Is) out=$OUT"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; md5sum pepo.py
stamp=$(date +%Y%m%d_%H%M%S); pids=()
if [[ -z $B ]]; then
    OMP_NUM_THREADS=16 taskset -c 0-15 $PY pepo.py run $COMB $CELLS $OUT $A > $OUT/lane_${PRESET}_A_$stamp.txt 2>&1 & pids+=($!)
else
    OMP_NUM_THREADS=8 taskset -c 0-7  $PY pepo.py run $COMB $CELLS $OUT $A > $OUT/lane_${PRESET}_A_$stamp.txt 2>&1 & pids+=($!)
    OMP_NUM_THREADS=8 taskset -c 8-15 $PY pepo.py run $COMB $CELLS $OUT $B > $OUT/lane_${PRESET}_B_$stamp.txt 2>&1 & pids+=($!)
fi
# forward a shutdown SIGTERM (or a manual stop) to the trainers so they checkpoint and exit; wait for all of them
for s in TERM USR1 INT; do trap "echo \"[lane] got SIG$s at \$(date -Is), forwarding\"; kill -$s ${pids[*]} 2>/dev/null" $s; done
rc=0; for p in "${pids[@]}"; do while kill -0 $p 2>/dev/null; do wait $p; done; wait $p || rc=$?; done
echo "[lane] end=$(date -Is) rc=$rc"; tail -n 3 $OUT/lane_${PRESET}_*_$stamp.txt
grep -h "RUN DONE\|RUN STOPPED" $OUT/lane_${PRESET}_*_$stamp.txt
exit $rc
