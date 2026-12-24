#!/usr/bin/env bash
# image sizes, tests, then a short real run for speed and memory
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 NW=16; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; set -e
$PY experiments/gg/test_win.py; $PY experiments/gg/test_geo.py | tail -1; $PY experiments/gg/test_gg.py | tail -1
[ -f out/gg/grid/size_train.pt ] || { $PY experiments/gg/gridfeat.py size train; $PY experiments/gg/gridfeat.py size eval; }
$PY - <<'P'
import torch; a=torch.load('out/gg/grid/size_train.pt').float(); b=torch.load('out/gg/reg/imsize.pt',weights_only=False).float(); print('sizes agree with imsize.pt:', (a==b).all(1).float().mean().item())
P
echo SMOKE0 END
$PY experiments/gg/board.py cache_grid
( sleep 75; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv; free -g | sed -n 2p ) &
timeout 420 $PY experiments/gg/gg.py --arm gg --d 64 --epochs 2 --seed 0 --geo --regions whole --grid win --smoke --out out/gg/runs/smokeW_$(date +%H%M%S); echo SMOKE1 END
