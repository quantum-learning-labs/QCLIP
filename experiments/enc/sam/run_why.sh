#!/usr/bin/env bash
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8; E=/cs/research/pplv/comp_bridge/qclip_wt/enc; exec /cs/research/pplv/comp_bridge/.venv/bin/python $E/experiments/enc/sam/why.py $E/out/enc/sam/ptr
