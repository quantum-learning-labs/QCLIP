#!/bin/bash
#$ -S /bin/bash
#$ -N wf8bprof
#$ -l h_rt=00:59:00
#$ -l s_rt=00:57:00
#$ -l tmem=32G
#$ -l h_vmem=96G
#$ -l gpu=true
#$ -pe gpu 1
#$ -l gpu_type=rtx3090|l40s|a100|a100_80|h100|a6000|a40|rtx6000ada|rtx4090
#$ -l h=!strangepork*&!seymour4*&!animal-206-2*&!seymour1*
#$ -o /SAN/intelsys/discoviz/tlimback_qclip/jobs/logs/
#$ -j y
# wf8b: s/step + peak memory of T2D vs T2DO (DO_NPAIR 32, and 64 for information) on any non-Pascal GPU (T2D baseline in the same job; RTX 3090 preferred but not required after 23 min in queue), real data, STEPS=9000 schedule, 90 steps each.
set -uo pipefail
echo "[job] $JOB_NAME $JOB_ID on $(hostname -s) start=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; W=$D/comb/wf8/t2ds; CODE=$W/code; OUT=$W/prof_$JOB_ID; mkdir -p $OUT; cd $CODE; md5sum pepo.py prof_do.py $W/dopairs_v2.pt
ENVS=PYTHONUNBUFFERED=1,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=4,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,COMB_SRC=$D/comb,GRP=$D/comb/edges8.pt,KEEP=$D/comb/cells8_keep.pt
ENVS=$ENVS,STEPS=9000,BS=256,STOP_AT=90,CKPT_EVERY=500,TF32=0,GATHER=select,MIX=G,STOP_EXIT=0,DO_PAIRS=$W/dopairs_v2.pt
PY=/opt/qclip_rt/env/bin/python
for spec in T2D:32 T2DO:32 T2DO:64; do arm=${spec%%:*}; np=${spec##*:}
    X="singularity exec --nv -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env $ENVS,DO_NPAIR=$np,PROF_TAG=${arm}_np$np $RT/ubuntu2404.sqfs"
    echo "[job] $spec start $(date -Is)"; $X $PY prof_do.py run $D/comb/comb.pt $D/comb/cells8.pt $OUT/${arm}_np$np $arm:0 2>&1 | grep -v "^have " | tail -12
done
echo "[job] end=$(date -Is)"
