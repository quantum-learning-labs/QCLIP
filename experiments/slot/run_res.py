# Run slot_svo.py --resources on a checkpoint with the exact args it was trained with: python run_res.py <ckpt.json> <out_prefix> [init]
import json, subprocess, sys, os
src, out = sys.argv[1], sys.argv[2]; init = len(sys.argv) > 3 and sys.argv[3] == 'init'
a = json.load(open(src))['args']
skip = {'out', 'resources', 'diag', 'evalck', 'fisher', 'ens', 'kd', 'entpow', 'dump'}
cmd = [sys.executable, 'experiments/slot/slot_svo.py']
for k, v in a.items():
    if k in skip or v is None: continue
    if isinstance(v, bool):
        if v: cmd.append(f'--{k}')
        continue
    if v == '' : continue
    cmd += [f'--{k}', str(v)]
cmd += ['--out', out, '--resources', 'init' if init else src[:-5] + '.pt']
print(' '.join(cmd), flush=True)
sys.exit(subprocess.call(cmd))
