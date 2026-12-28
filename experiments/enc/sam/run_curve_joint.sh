#!/usr/bin/env bash
E=/cs/research/pplv/comp_bridge/qclip_wt/enc; cd $E/experiments/enc/sam; export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 ENC_FEATS=/tmp/tlimback_enc/ REL=$E/out/enc/sam/joint/rel.pt; PY=/cs/research/pplv/comp_bridge/.venv/bin/python; R=$E/out/enc/sam/regs
one() { O=$E/out/enc/sam/joint_p$1; PHOTOS=$1 $PY joint.py $R $O run {I,C,J}:{0,1,2} && $PY group.py $R $O score sam,mix,true; }
one 2375 > >(sed 's/^/[2375] /') 2>&1 & one 4750 > >(sed 's/^/[4750] /') 2>&1 & wait
$PY group.py $R $E/out/enc/sam/joint score sam,mix,true | sed 's/^/[9500] /'
$PY - <<'P'
import torch
E='/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; Z={n:torch.load(f'{E}joint{s}/group_sam_mix_true.pt')[0] for n,s in ((2375,'_p2375'),(4750,'_p4750'),(9500,''))}
n=530; J=torch.randint(n,(10000,n),generator=torch.Generator().manual_seed(0))
for k in ('sam','mix','true'):
    print('CURVE', k, {m: (round(z[k,'J'][0].mean().item(),3), round((z[k,'J'][0]-z[k,'C'][0]).mean().item(),3)) for m,z in Z.items()}, '(J right, J - C)')
    d=Z[9500][k,'J'][0]-Z[4750][k,'J'][0]; q=d[J].mean(1).quantile(torch.tensor([.025,.975]).double()); print(f'  J, 9500 - 4750: {d.mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]')
print('JOINT CURVE DONE')
P
