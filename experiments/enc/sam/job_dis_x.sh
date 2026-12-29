#!/bin/bash
#$ -S /bin/bash
#$ -N dis_x
#$ -l h_rt=11:59:00
#$ -l tmem=24G
#$ -l h_vmem=64G
#$ -l gpu=true
#$ -pe gpu 1
#$ -l gpu_type=l40s|a100|a100_80|h100|a6000|a40|rtx6000ada
#$ -l h=!strangepork*&!seymour4*&!animal-206-2*&!seymour1*
#$ -j y
set -uo pipefail
echo "[job] $JOB_NAME $JOB_ID on $(hostname -s) start=$(date -Is)"
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; cd $D/comb
X="singularity exec --nv -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env PYTHONUNBUFFERED=1,OMP_NUM_THREADS=4 $RT/ubuntu2404.sqfs"; PY=/opt/qclip_rt/env/bin/python
$X $PY -c "import torch; torch.zeros(1,device='cuda')" || { echo "[job] GPU unusable"; exit 99; }
export SINGULARITYENV_SAMF=$D/comb/f2/dis_sam.pt; $X $PY comb2.py run comb.pt out/comb_Ux Ux {C,J}:{0,1,2} || exit 1
echo "[job] end=$(date -Is)"
