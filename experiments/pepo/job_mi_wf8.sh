#!/bin/bash
#$ -S /bin/bash
#$ -N wf8mi
#$ -l h_rt=00:59:00
#$ -l tmem=12G
#$ -l h_vmem=48G
#$ -j y
# wf8: neighbour MI at init on 256 held (non-dev) photos for T2 and T2D (seed 0, same build as run()): the field must not change it. CPU only.
set -uo pipefail
echo "[job] $JOB_NAME $JOB_ID on $(hostname -s) start=$(date -Is)"
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; W=$D/comb/wf8; CODE=$W/code; OUT=$W/mi_$JOB_ID; mkdir -p $OUT; cd $CODE; md5sum pepo.py smoke_mi.py
X="singularity exec -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env PYTHONUNBUFFERED=1,PYTHONDONTWRITEBYTECODE=1,COMB_SRC=$D/comb,DEV=cpu,OMP_NUM_THREADS=4 $RT/ubuntu2404.sqfs"; PY=/opt/qclip_rt/env/bin/python
for A in T2 T2D; do $X $PY smoke_mi.py $D/comb/comb.pt $D/comb/cells8.pt $D/comb/cells8_keep.pt $A 0 > $OUT/mi_$A.txt 2>&1; echo "mi $A rc=$?" | tee -a $OUT/rc.txt; grep SMOKE_MI $OUT/mi_$A.txt; done
echo "[job] end=$(date -Is)"
