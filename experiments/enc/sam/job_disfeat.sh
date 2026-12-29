#!/bin/bash
#$ -S /bin/bash
#$ -N dis_feat
#$ -l h_rt=11:59:00
#$ -l tmem=24G
#$ -l h_vmem=64G
#$ -l gpu=true
#$ -pe gpu 1
#$ -l gpu_type=l40s|a100|a100_80|h100|a6000|a40|rtx6000ada|rtx4090|rtx3090
#$ -l h=!strangepork*&!seymour4*&!animal-206-2*&!seymour1*
#$ -j y
set -uo pipefail
echo "[job] $JOB_NAME $JOB_ID on $(hostname -s) start=$(date -Is)"
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; cd $D/comb/f2
X="singularity exec --nv -H $D/comb/f2/home:/home/gg -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env PYTHONUNBUFFERED=1,HF_HUB_OFFLINE=1,PYTHONPATH=$D/gg/wt,OMP_NUM_THREADS=4 $RT/ubuntu2404.sqfs"; PY=/opt/qclip_rt/env/bin/python
$X $PY -c "import torch; torch.zeros(1,device='cuda')" || { echo "[job] GPU unusable"; exit 99; }
$X $PY dis_feat.py || exit 1
$X $PY -c "import torch; g = torch.load('group_fresh2.pt'); torch.save(dict(ids=g['ids'], det=g['det'], sam38=g['sam']), 'allsam2_in.pt')" && $X $PY allsam2.py || exit 1
echo "[job] end=$(date -Is)"
