#!/bin/bash
export PYTHONUNBUFFERED=1 ROLE_RHO=0.0 ROLE_D=128 ROLE_K=96
/cs/research/pplv/comp_bridge/.venv/bin/python experiments/theory/role_ident.py out/theory/role_ident_rho0_wide.json grole,grole_h,grole_bil 0.0
