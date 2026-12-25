#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/joint2.py; echo JOINT2 END
