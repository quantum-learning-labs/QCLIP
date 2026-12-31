#!/bin/bash
# PEPO Stage A, M4b arms T2N2 / T2NR (wf6, 31 Dec 2026) on ONE pool GPU, through scripts/run_gpu.sh.  NOT launched by wf6: see the wf6 launch note.
# Usage (on the node, from this directory): bash stageA_n2_lane.sh <lambda> <out_tag> <arm:seed>...
#   e.g. bash stageA_n2_lane.sh 1 core1_n2l1 T2N2:0 T2NR:0
# One D = 2 process (taskset 0-15), jobs one after another (about 4 h per 9,000-step seed).  Same env as stageA_queue2.sh plus N2_PIECES / N2_LAMBDA.
# One out_tag per lambda: run files are named {arm}_s{seed} without the lambda, so two lambdas in one directory would collide (asserted below).
# Resume: checkpoints every 500 steps and on SIGTERM; relaunch the same lambda, tag and jobs with a new run_name.
set -uo pipefail
LAM=${1:?lambda}; TAG=${2:?out_tag}; shift 2; JOBS="$*"; [[ -n $JOBS ]] || { echo "no jobs"; exit 2; }
for j in $JOBS; do case ${j%%:*} in T2N2|T2NR) ;; *) echo "[n2lane] $j: this lane runs only T2N2 / T2NR"; exit 2 ;; esac; done
W=$(cd "$(dirname "$0")" && pwd); cd $W; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
IN=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf4/inputs; COMB=/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam/rd_wf3/comb.pt
N2P=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf6/inputs/n2pieces.pt; N2MD5=2c8a5cda3dbb44983b1109d2393c64b8
OUT=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf5/stageA/$TAG; mkdir -p $OUT
if [[ -f $OUT/N2_LAMBDA ]]; then [[ $(cat $OUT/N2_LAMBDA) == "$LAM" ]] || { echo "[n2lane] $OUT was used with lambda $(cat $OUT/N2_LAMBDA), not $LAM"; exit 2; }; else echo "$LAM" > $OUT/N2_LAMBDA; fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TF32=0 STEPS=9000 BS=256 CKPT_EVERY=500 STOP_EXIT=3 \
       COMB_SRC=/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam GRP=$IN/edges8.pt KEEP=$IN/cells8_keep.pt GATHER=select N2_PIECES=$N2P N2_LAMBDA=$LAM
for f in $COMB $IN/cells8.pt $GRP $KEEP $N2P $COMB_SRC/joint.py; do [[ -f $f ]] || { echo "[n2lane] missing $f"; exit 1; }; done
[[ $(md5sum < $N2P | cut -d' ' -f1) == $N2MD5 ]] || { echo "[n2lane] n2pieces.pt md5 mismatch"; exit 1; }
echo "[n2lane] lambda $LAM on $(hostname -s) start=$(date -Is) out=$OUT jobs: $JOBS"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; md5sum pepo.py
stamp=$(date +%Y%m%d_%H%M%S)
OMP_NUM_THREADS=16 taskset -c 0-15 $PY pepo.py run $COMB $IN/cells8.pt $OUT $JOBS > $OUT/n2lane_$stamp.txt 2>&1 & pid=$!
for s in TERM USR1 INT; do trap "echo \"[n2lane] got SIG$s at \$(date -Is), forwarding\"; kill -$s $pid 2>/dev/null" $s; done
while kill -0 $pid 2>/dev/null; do wait $pid; done; wait $pid; rc=$?
echo "[n2lane] end=$(date -Is) rc=$rc"; grep -h "\[N2\]\|RUN DONE\|RUN STOPPED\|Error\|Traceback" $OUT/n2lane_$stamp.txt | tail -6
exit $rc
