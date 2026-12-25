#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/ptraudit.py; echo PTRAUDIT END
