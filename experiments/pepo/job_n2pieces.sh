#!/bin/bash
#$ -S /bin/bash
#$ -N wf6n2p
#$ -l h_rt=00:59:00
#$ -l tmem=24G
#$ -l h_vmem=48G
#$ -j y
# wf6: piece table for T2N2 / T2NR (n2pieces.py build), CPU only.
set -uo pipefail
echo "[job] $JOB_NAME $JOB_ID on $(hostname -s) start=$(date -Is)"
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; C=$D/comb; W=$C/wf6; cd $W/code; md5sum n2pieces.py
X="singularity exec -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env PYTHONUNBUFFERED=1,PYTHONDONTWRITEBYTECODE=1,OMP_NUM_THREADS=1 $RT/ubuntu2404.sqfs"; PY=/opt/qclip_rt/env/bin/python
$X $PY n2pieces.py build $C/comb.pt $C/wf3/rows.pt $C/pan8.pt $C/wf3/panoptic_annotations_trainval2017.zip $D/jobs/tcdq_tw/tw3data/relationships.json $D/sealed2/in/image_data.json $W/in/struct.pkl $W/in/lemmas.json $W/in/img_coco_train2017.pt $W/n2pieces.pt
echo "[job] rc=$? end=$(date -Is)"; md5sum $W/n2pieces.pt 2>/dev/null
