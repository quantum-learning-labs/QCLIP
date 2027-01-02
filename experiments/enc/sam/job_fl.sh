#!/bin/bash
#$ -S /bin/bash
#$ -N fl_gen
#$ -l h_rt=01:30:00
#$ -l tmem=24G
#$ -l h_vmem=32G
#$ -o /SAN/intelsys/discoviz/tlimback_qclip/jobs/logs/
#$ -j y
set -euo pipefail
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; C=$D/sealed2/code_fl; cd $C
X="singularity exec -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ --env PYTHONUNBUFFERED=1 $RT/ubuntu2404.sqfs /opt/qclip_rt/env/bin/python"
$X test_regroup_fl.py $C
RF=$D/sealed2/in/refs/relationships.json
[ -e $RF ] || cp $D/jobs/tcdq_tw/tw3data/relationships.json $RF
( cd $D/sealed2/in/refs && md5sum relationships.json ); [ -e $RF.md5 ] || ( cd $D/sealed2/in/refs && md5sum relationships.json > relationships.json.md5 )
$X genericity.py $D/sealed2/in $D/sealed2/out $RF $C/fresh2_items.json $C/audit1_key.json $C/audit1_answers.tsv $C/rule.py
ls -la $D/sealed2/out/*_fl.json $D/sealed2/out/g_table.json $D/sealed2/out/tau_freeze.json
