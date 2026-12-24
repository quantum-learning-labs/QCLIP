#!/bin/bash
cd /cs/research/pplv/comp_bridge/qclip_wt/idt; export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
/cs/research/pplv/comp_bridge/.venv/bin/python experiments/idt/t1_split.py out/idt/t1_split.json > /cs/research/pplv/comp_bridge/logs/idt_t1_split.log 2>&1; tail -1 /cs/research/pplv/comp_bridge/logs/idt_t1_split.log
