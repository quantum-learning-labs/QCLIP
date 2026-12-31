#!/bin/bash
# wf5 P4 smoke on one pool GPU (through scripts/run_gpu.sh): unit tests on CPU cores 16-23 in parallel with a 600-step real-data T2 run on the GPU
# (taskset 0-15), then neighbour MI at init vs trained on 256 held non-dev photos.  Usage: bash smoke_lane.sh <out_tag>
set -uo pipefail
TAG=${1:?tag}
W=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf5; cd $W; PY=/cs/research/pplv/comp_bridge/.venv/bin/python
IN=/cs/research/pplv/comp_bridge/qclip_wt/scratch_wf3/wf4/inputs; COMB=/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam/rd_wf3/comb.pt
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TF32=0 \
       COMB_SRC=/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam
OUT=$W/smoke/$TAG; mkdir -p $OUT/tests
echo "[smoke] $(hostname -s) start=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; md5sum pepo.py
# CPU tests (DEV=cpu, never the GPU), cores 16-23
( export DEV=cpu OMP_NUM_THREADS=4
  taskset -c 16-19 $PY test_wf5.py $OUT/tests/wf5 > $OUT/tests/test_wf5.txt 2>&1; echo "test_wf5 rc=$?" >> $OUT/tests/rc.txt
  taskset -c 16-19 $PY test_pepo.py > $OUT/tests/test_pepo.txt 2>&1; echo "test_pepo rc=$?" >> $OUT/tests/rc.txt ) &
tp1=$!
( export DEV=cpu OMP_NUM_THREADS=4 KEEP=none
  taskset -c 20-23 $PY test_resume.py $OUT/tests/resume > $OUT/tests/test_resume.txt 2>&1; echo "test_resume rc=$?" >> $OUT/tests/rc.txt ) &
tp2=$!
# GPU smoke: T2 seed 0, 600 steps (eval every 50), checkpoint at 500
STEPS=600 CKPT_EVERY=500 KEEP=$IN/cells8_keep.pt GRP=$IN/edges8.pt OMP_NUM_THREADS=16 taskset -c 0-15 \
    $PY pepo.py run $COMB $IN/cells8.pt $OUT/run T2:0 > $OUT/run_T2.txt 2>&1
echo "[smoke] run rc=$? at $(date -Is)"
OMP_NUM_THREADS=16 taskset -c 0-15 $PY smoke_mi.py $COMB $IN/cells8.pt $IN/cells8_keep.pt T2 0 $OUT/run/T2_s0_last.pt $OUT/run/T2_s0.pt > $OUT/smoke_mi.txt 2>&1
echo "[smoke] mi rc=$?"
wait $tp1 $tp2; cat $OUT/tests/rc.txt; grep -h "FAIL\|WF5 TEST\|RESUME TEST" $OUT/tests/*.txt | head -20
echo "[smoke] end=$(date -Is)"
