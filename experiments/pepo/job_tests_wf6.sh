#!/bin/bash
#$ -S /bin/bash
#$ -N wf6ta
#$ -l h_rt=00:59:00
#$ -l tmem=8G
#$ -l h_vmem=48G

#$ -j y
# wf6: unit tests of pepo.py with T2N2 / T2NR (test_wf6 incl. bit-identity vs bf7cfe04, test_wf5, test_pepo, test_resume), CPU only.
set -uo pipefail
echo "[job] $JOB_NAME $JOB_ID on $(hostname -s) start=$(date -Is)"
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; W=$D/comb/wf6; CODE=$W/code; OUT=$W/tests_$JOB_ID; mkdir -p $OUT; cd $CODE; md5sum *.py
X="singularity exec -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env PYTHONUNBUFFERED=1,PYTHONDONTWRITEBYTECODE=1,COMB_SRC=$D/comb,DEV=cpu,OMP_NUM_THREADS=1 $RT/ubuntu2404.sqfs"; PY=/opt/qclip_rt/env/bin/python
$X env PEPO_REF=$CODE/pepo_ref_bf7cfe04.py $PY test_wf6.py $OUT/wf6 > $OUT/test_wf6.txt 2>&1; echo "test_wf6 rc=$?" | tee -a $OUT/rc.txt
grep -h "FAIL\|TEST\|RESUME" $OUT/*.txt | tail -40
echo "[job] end=$(date -Is)"
