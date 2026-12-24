#!/usr/bin/env bash
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 /cs/research/pplv/comp_bridge/.venv/bin/python experiments/gg/leak.py gg_e30d64_s0 rw_e30d64_s0 g2_e30d64_s0 g2_e30d64_s1 gd_e30d64_s0 gd_e30d64_s1 gw_e30d64_s0 gw_e30d64_s1 gw_e30d64_s2; echo LEAK END
