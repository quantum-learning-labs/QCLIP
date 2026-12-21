#!/bin/bash
export PYTHONUNBUFFERED=1 ROLE_RHO=0.8 ROLE_D=128 ROLE_K=96
/cs/research/pplv/comp_bridge/.venv/bin/python experiments/theory/role_ident.py out/theory/role_ident_rho08_wide.json gverb,grole,grole_h,grole_bil 0.0
