#!/bin/bash
#$ -S /bin/bash
#$ -N wf8dop2
#$ -l h_rt=00:59:00
#$ -l tmem=24G
#$ -l h_vmem=48G
#$ -o /SAN/intelsys/discoviz/tlimback_qclip/jobs/logs/
#$ -j y
# wf8: same-object pair table for T2DO (dopairs.py build), CPU only.
set -uo pipefail
echo "[job] $JOB_NAME $JOB_ID on $(hostname -s) start=$(date -Is)"
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; C=$D/comb; W6=$C/wf6; W=$C/wf8/t2ds; cd $W/code; md5sum dopairs.py n2pieces.py
X="singularity exec -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env PYTHONUNBUFFERED=1,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=1 $RT/ubuntu2404.sqfs"; PY=/opt/qclip_rt/env/bin/python
$X $PY dopairs.py build $C/comb.pt $C/wf3/rows.pt $D/jobs/tcdq_tw/tw3data/relationships.json $D/sealed2/in/image_data.json $W6/in/struct.pkl $W6/in/lemmas.json $W6/in/img_coco_train2017.pt $C/cells8_keep.pt $W/dopairs_v2.pt
echo "[job] rc=$? end=$(date -Is)"; md5sum $W/dopairs_v2.pt 2>/dev/null
