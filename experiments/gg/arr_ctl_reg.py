"""Same reader with and without the region text: does what teaches composition cost COCO recall?  Paired over descriptions; CPU.   -> out/gg/arr/ctl/region_effect.json"""
import os, sys, json; here = os.path.dirname(os.path.abspath(__file__)); cs = open(os.path.join(here, 'arr_pairs_ctl.py')).read(); sys.argv = ['arr_pairs_ctl.py', 'none']; K = {'__name__': 'ctl', '__file__': os.path.join(here, 'arr_pairs_ctl.py')}; exec(compile(cs[:cs.index("if MODE == 'zero':")], 'ctl_prefix', 'exec'), K); import torch
win = lambda u, v: (u > v).float() + .5 * (u == v).float(); R = {}; L = json.load(open('out/gg/arr/leak.json')); COCO = {'caption_sum': (421.3, 410.7), 'triples_sum': (385.2, 373.6)}
def boot(v, g, n=4000): _, g = torch.unique(g, return_inverse=True); v = torch.zeros(int(g.max()) + 1).index_add_(0, g, v) / torch.bincount(g); z = v[torch.randint(len(v), (n, len(v)), generator=torch.Generator().manual_seed(0))].mean(1); return [v.mean().item(), z.quantile(.025).item(), z.quantile(.975).item()]
for t, q in K['TESTS'].items():
    a, b, x, y = K['SW'][t].T; gs = sorted({z['g'] for z in q}); g = torch.tensor([gs.index(z['g']) for z in q]); clean = ~torch.tensor(L[t]['items']); s = lambda f: sum(win(P[a, x] + P[b, y], P[a, y] + P[b, x]) for P in (torch.load(f'{K["CT"]}{f}_s{k}.pt') for k in range(3))) / 3
    for f in COCO:
        for n, m in (('all', torch.ones(len(q), dtype=torch.bool)), ('no tested fact in the training text', clean)): R[f'{t} {f} {n}'] = d = boot((s(f + '_reg') - s(f))[m], g[m]); print(f'{t:10s} {f:12s} {n:36s} with - without region text %+.3f [%+.3f, %+.3f]' % tuple(d), f'   COCO5k {COCO[f][0]} -> {COCO[f][1]}')
json.dump(R, open(K['CT'] + 'region_effect.json', 'w'), indent=1); print('REG DONE')
