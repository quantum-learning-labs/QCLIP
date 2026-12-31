#!/bin/bash
#$ -S /bin/bash
#$ -N __NAME__
#$ -l h_rt=00:59:00
#$ -l s_rt=00:56:00
#$ -l tmem=32G
#$ -l h_vmem=96G
#$ -l gpu=true
#$ -pe gpu 1
#$ -l gpu_type=l40s|a100|a100_80|h100|a6000|a40|rtx6000ada|rtx4090|rtx3090
#$ -l h=!strangepork*&!seymour4*&!animal-206-2*&!seymour1*
#$ -o /SAN/intelsys/discoviz/tlimback_qclip/jobs/logs/
#$ -j y
# PEPO Stage A, one arm:seed per job, chained 1 h links (template; filled in by submit_stageA_chain.sh: __NAME__ __JOB__ __CODE__ __OUT__ __SHA__).
# Each link resumes from __OUT__/<arm>_s<seed>.ckpt.pt (pepo.py run(): checkpoint every CKPT_EVERY steps, at MAX_SEC, and on SIGUSR1 = s_rt / SIGTERM),
# so a 9,000-step D = 2 seed (3.8 h on a 3090 Ti) needs about 5 links; links after the finish print "RUN DONE (nothing to do)" within seconds (no data load).
# Exclusive-process GPUs: one training process per job.  Never the cluster home: code, data, outputs and logs on discoviz only.
set -uo pipefail
echo "[job] $JOB_NAME $JOB_ID on $(hostname -s) start=$(date -Is)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; CODE=__CODE__; OUT=__OUT__; mkdir -p $OUT; cd $CODE
ENVS=PYTHONUNBUFFERED=1,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=4,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,QCLIP_GIT_COMMIT=__SHA__
ENVS=$ENVS,COMB_SRC=$D/comb,GRP=$D/comb/edges8.pt,STEPS=9000,CKPT_EVERY=500,MAX_SEC=3000,TF32=0
X="singularity exec --nv -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env $ENVS $RT/ubuntu2404.sqfs"; PY=/opt/qclip_rt/env/bin/python
md5sum pepo.py
$X $PY -c "import torch; torch.zeros(1, device='cuda')" || { echo "[job] GPU unusable"; exit 1; }   # not 99: SGE would reschedule

fwd_run() {   # run "$@" in the background, forward TERM/USR1/USR2/XCPU/INT to it, return its exit code (tested in job_resume_test.sh)
    "$@" & local c=$!
    for s in TERM USR1 USR2 XCPU INT; do trap "echo \"[job] got SIG$s, forwarding to $c\"; kill -$s $c 2>/dev/null" $s; done
    while kill -0 $c 2>/dev/null; do wait $c; done; wait $c; local rc=$?
    trap - TERM USR1 USR2 XCPU INT; return $rc
}
fwd_run $X $PY pepo.py run $D/comb/comb.pt $D/comb/cells8.pt $OUT __JOB__; rc=$?
echo "[job] pepo exit $rc end=$(date -Is)"; exit $(( rc == 99 || rc == 100 ? 1 : rc ))
