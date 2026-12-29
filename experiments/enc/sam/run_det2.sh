# detector on the 953 fresh photos, CPU; throwaway runtime on the node's own disk
set -eo pipefail
cd /cs/research/pplv/comp_bridge/qclip_wt/gg; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_CACHE_DIR=/tmp/tlimback_react_pip; V=/tmp/tlimback_react; H=/cs/student/ug/2021/tlimback/tlim_scratch/s7; O=/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam; mkdir -p -m 700 /tmp/tlimback_scale
[ -d $V ] || { /cs/research/pplv/comp_bridge/.venv/bin/python -m venv $V; $V/bin/pip install -q --no-cache-dir onnxruntime opencv-python-headless numpy 2>&1 | tail -2; }
sed "s/CUDAExecutionProvider/CPUExecutionProvider/g" tools/tn/s7_react_infer.py > /tmp/tlimback_scale/react_cpu.py; sed -i 's/k % 2000 == 0/k % 50 == 0/' /tmp/tlimback_scale/react_cpu.py
[ -f data/psg/react/react_pp_yolo12m.onnx ] && $V/bin/python /tmp/tlimback_scale/react_cpu.py $H data/psg/react/react_pp_yolo12m.onnx $O/fresh2_photos.zip $O/fresh2_raw.npz 2>&1 | grep -v Warning
