#!/usr/bin/env bash
# Stage 0 (scoreboard) + Q0 (patch-label correlation) on one pool node
cd /cs/research/pplv/comp_bridge/qclip_wt/gg
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/cs/research/pplv/comp_bridge/.venv/bin/python; L=/cs/research/pplv/comp_bridge/logs; E=experiments/gg
hostname; $PY -c "import torch; x=torch.randn(9,9).cuda(); print('cuda ok', (x@x).sum().item())" || exit 1
( $PY $E/q0.py extract ViT-B/32 7 > $L/q0_x7.log 2>&1 && $PY $E/q0.py fit 7 0 > $L/q0_f7_s0.log 2>&1; $PY $E/q0.py fit 7 1 > $L/q0_f7_s1.log 2>&1 ) &
( $PY $E/board.py cache > $L/s0_cache.log 2>&1 || exit 1
  $PY $E/board.py coco gg_e30d64_s0 gg_e30d64_s1 gg_e30_s0 gg_e30_s1 gg_e30_s2 gg_e30_s3 gg_e30ng_s0 gg_e30ng_s1 > $L/s0_coco.log 2>&1 &
  $PY $E/board.py text clip blind_e30_s0 blind_e30_s1 blind_e30_s2 blind_e30_s3 gg_e30_s0 gg_e30_s1 gg_e30_s2 gg_e30_s3 gg_e30d64_s0 gg_e30d64_s1 gg_e30ng_s0 gg_e30ng_s1 verb_e30_s0 verb_e30_s1 > $L/s0_text.log 2>&1
  $PY $E/audit.py point2 gg_e30_s2 gg_e30_s3 gg_e30d64_s1 verb_e30_s1 > $L/s0_point2.log 2>&1
  $PY $E/board.py text ggp_e30_s0 ggp_e30_s1 ggp_e30_s2 ggp_e30_s3 ggp_e30d64_s0 ggp_e30d64_s1 > $L/s0_text2.log 2>&1
  wait; $PY $E/board.py summary > $L/s0_summary.log 2>&1 ) &
wait; echo STAGE0 DONE
