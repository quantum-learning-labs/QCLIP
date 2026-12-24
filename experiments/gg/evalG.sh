#!/usr/bin/env bash
# evaluation of the geometry-role arms that have finished; new files only (existing score files are kept)
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs
have() { for r in "$@"; do [ -f out/gg/runs/$r/results.json ] && echo $r; done; }; new() { for r in "$@"; do [ -f out/gg/board/text2_$r.pt ] || echo $r; done; }
s3() { echo $1_e30d64_s0 $1_e30d64_s1 $1_e30d64_s2; }
O=$(have $(s3 gg) $(s3 rw) $(s3 g1) $(s3 g2)); N=$(have $(s3 g3)); echo "old parses: $O"; echo "new parses: $N"
BAL_OUT=geo $PY experiments/gg/balanced.py $O > $L/geo_bal.log 2>&1 &
T=$(new $O); [ -n "$T" ] && $PY experiments/gg/board.py text $T > $L/geo_text.log 2>&1 &
[ -n "$N" ] && { BAL_OUT=geo GG_STRUCT=2 $PY experiments/gg/balanced.py $N > $L/geo_bal3.log 2>&1; T=$(new $N); [ -n "$T" ] && GG_STRUCT=2 $PY experiments/gg/board.py text $T > $L/geo_text3.log 2>&1; } &
wait
C=$(for r in $(have g1_e30d64_s0 g1_e30d64_s1 g1_e30d64_s2 g2_e30d64_s0 g2_e30d64_s1 g2_e30d64_s2 rw_e30d64_s2); do [ -f out/gg/board/coco_$r.json ] || echo $r; done); [ -n "$C" ] && $PY experiments/gg/board.py coco $C > $L/geo_coco.log 2>&1
[ -n "$N" ] && GG_STRUCT=2 $PY experiments/gg/board.py coco $N > $L/geo_coco3.log 2>&1
$PY experiments/gg/geocmp.py | tee out/gg/board/geocmp.txt; echo EVALG DONE
