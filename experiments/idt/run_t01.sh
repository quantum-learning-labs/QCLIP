#!/bin/bash
I=/cs/research/pplv/comp_bridge/qclip_wt/idt; GGW=/cs/research/pplv/comp_bridge/qclip_wt/gg; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
bash /cs/research/pplv/comp_bridge/qclip_wt/shotcost/tools/sc/cudachk.sh | grep -q "cuda True" || { echo "CUDA FAIL"; exit 1; }
cd $I; $PY experiments/idt/t1_info.py out/idt/t1_info.json > $L/idt_t1_info.log 2>&1 & 
cd $I; $PY experiments/idt/t1_local.py out/idt/t1_local.json > $L/idt_t1_local.log 2>&1 &
( cd $GGW; PYTHONPATH=.:experiments/gg $PY $I/experiments/idt/t0_info.py $I/out/idt/t0_info.json gg_e30d64_s0 gg_e30d64_s1 gg_e30_s0 gg_e30_s1 gg_e30_s2 gg_e30_s3 > $L/idt_t0_info.log 2>&1 ) &
wait; echo "[idt] end $(date -Is)"
