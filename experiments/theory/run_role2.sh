#!/bin/bash
export PYTHONUNBUFFERED=1
/cs/research/pplv/comp_bridge/.venv/bin/python experiments/theory/role_ident.py out/theory/role_ident_c0.json gverb,grole,grole_bil,ctx 0.0,0.3
