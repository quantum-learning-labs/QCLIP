#!/bin/bash
#$ -S /bin/bash
#$ -N fl2_gen
#$ -l h_rt=01:30:00
#$ -l tmem=24G
#$ -l h_vmem=32G
#$ -o /SAN/intelsys/discoviz/tlimback_qclip/jobs/logs/
#$ -j y
set -euo pipefail
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; C=$D/sealed2/code_fl2; O=$D/sealed2/out; I=$D/sealed2/in; cd $C
export PYTHONDONTWRITEBYTECODE=1
X="singularity exec -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env PYTHONUNBUFFERED=1 $RT/ubuntu2404.sqfs /opt/qclip_rt/env/bin/python"
$X test_regroup_fl.py $C
$X apply_fl2.py $I $O $D/sealed2/code_fl/fresh2_items.json $D/sealed2/code_fl/audit1_key.json $D/sealed2/code_fl/audit1_answers.tsv $I/audit2_key/key.json $C/audit2_answers.tsv
$X audit_fl2.py $I $O/sealed2_items_fl2.json $D/sealed2/code_fl/audit1_key.json $I/audit2_key/key.json $I/audit3_key/key.json
ls -l $I/audit3b; ls $I/audit3b_key; (cd $O && md5sum rule_fl2_freeze.json sealed2_items_fl2.json fresh2_items_fl2.json fl2_report.json audit3b_leak.json)
