#!/bin/bash
#$ -S /bin/bash
#$ -N wf8btest
#$ -l h_rt=00:59:00
#$ -l tmem=8G
#$ -l h_vmem=48G
#$ -o /SAN/intelsys/discoviz/tlimback_qclip/jobs/logs/
#$ -j y
# wf8b: unit tests of pepo.py with arm T2DO (test_wf8b incl. brute force + bit-identity vs cc82c0cb; test_wf8 vs 63fbefb; test_wf6 vs bf7cfe04; test_pepo; test_wf5), CPU only.
set -uo pipefail
echo "[job] $JOB_NAME $JOB_ID on $(hostname -s) start=$(date -Is)"
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; W=$D/comb/wf8/t2ds; CODE=$W/code; OUT=$W/tests_$JOB_ID; mkdir -p $OUT; cd $CODE; md5sum *.py
X="singularity exec -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env PYTHONUNBUFFERED=1,PYTHONDONTWRITEBYTECODE=1,COMB_SRC=$D/comb,DEV=cpu,OMP_NUM_THREADS=1 $RT/ubuntu2404.sqfs"; PY=/opt/qclip_rt/env/bin/python
$X env PEPO_REF=$CODE/pepo_ref_cc82c0cb.py $PY test_wf8b.py $OUT/wf8b > $OUT/test_wf8b.txt 2>&1; echo "test_wf8b rc=$?" | tee -a $OUT/rc.txt
$X env PEPO_REF=$CODE/pepo_ref_63fbefb.py COMB=$D/comb/comb.pt $PY test_wf8.py $OUT/wf8 > $OUT/test_wf8.txt 2>&1; echo "test_wf8 rc=$?" | tee -a $OUT/rc.txt
$X $PY test_pepo.py > $OUT/test_pepo.txt 2>&1; echo "test_pepo rc=$?" | tee -a $OUT/rc.txt
$X env PEPO_REF=$CODE/pepo_ref_bf7cfe04.py $PY test_wf6.py $OUT/wf6 > $OUT/test_wf6.txt 2>&1; echo "test_wf6 rc=$?" | tee -a $OUT/rc.txt
$X $PY test_wf5.py $OUT/wf5 > $OUT/test_wf5.txt 2>&1; echo "test_wf5 rc=$?" | tee -a $OUT/rc.txt
grep -h "FAIL\|TEST\|RESUME" $OUT/*.txt | tail -40
echo "[job] end=$(date -Is)"
