#!/usr/bin/env bash
# diag + combo (vs blind<btag>_s<seed>) for each <arm><tag>_s<seed>, then ground.py. bash experiments/gg/evals.sh <tag> <arms,> <seeds,> <btag> [nobj]
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
tag=$1; arms=$2; seeds=$3; btag=$4; nobj=${5:-12}
PY="taskset -c 0-7 /cs/research/pplv/comp_bridge/.venv/bin/python"
for s in ${seeds//,/ }; do for a in ${arms//,/ }; do
  r=out/gg/runs/${a}${tag}_s$s
  [ -f $r/results.json ] || { echo "missing $r"; continue; }
  [ -f $r/diag.json ] || $PY experiments/gg/diag.py $r
  $PY experiments/gg/combo.py $r out/gg/runs/blind${btag}_s$s
done; done
$PY experiments/gg/ground.py out/gg/ground${tag}_s${seeds//,/}.json "$tag" "$arms" "$seeds" "$btag" $nobj
