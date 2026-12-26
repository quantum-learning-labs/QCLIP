#!/usr/bin/env bash
# after allB.sh: calibrated comparison of F (proper) and C64 (c64, both), then the marks of jobs 2 and 3.1
cd /cs/research/pplv/comp_bridge/qclip_wt/gg || exit 1; E=experiments/gg
bash $E/dials.sh proper & bash $E/dials.sh c64 both & wait
CUDA_VISIBLE_DEVICES= PYTHONPATH=. /cs/research/pplv/comp_bridge/.venv/bin/python $E/cmpM.py; echo ALLC END
