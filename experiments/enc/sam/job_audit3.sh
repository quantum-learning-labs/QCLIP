#!/bin/bash
#$ -S /bin/bash
#$ -N fl_audit3
#$ -l h_rt=00:20:00
#$ -l tmem=8G
#$ -l h_vmem=16G
#$ -o /SAN/intelsys/discoviz/tlimback_qclip/jobs/logs/
#$ -j y
set -euo pipefail
D=/SAN/intelsys/discoviz/tlimback_qclip; RT=$D/runtime; C=$D/sealed2/code_fl; cd $C
X="singularity exec -B /SAN/intelsys/discoviz -B $RT/qclip_rt.sqfs:/opt/qclip_rt:image-src=/ $RT/ubuntu2404.sqfs /opt/qclip_rt/env/bin/python"
# audit-2 photo ids only: nothing else of that key is printed or stored
$X -c "import json,sys; print(json.dumps([x['i'] for x in json.load(open(sys.argv[1]))['items']]))" $D/sealed2/in/audit2_key/key.json > $C/seen_audit2.json
$X audit_fl.py $D/sealed2/in $D/sealed2/out/sealed2_items_fl.json $C/seen60.json $C/seen_audit2.json
ls -la $D/sealed2/in/audit3; ls $D/sealed2/in/audit3_key
