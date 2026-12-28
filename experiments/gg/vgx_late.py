"""Post hoc, after a reviewer's finding: the trained sentence readers (stored weights, never trained on crops) read phrase by phrase, every phrase on its BEST site (12 detector crops + whole photo), scores added.  No retraining.
 natural pairs (new and first test), COCO5k, and the controls 'mean over sites' and 'sites of another photo'.     vgx_late.py <triples|caption>   -> out/gg/vgx/late_<unit>.json, cells/late_<unit>_s*.pt"""
import json, os, pickle, sys, time, torch, torch.nn.functional as F, numpy as np
unit = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); O = 'out/gg/vgx/'; dev = 'cuda'; t0 = time.time(); tell = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); import vgx_report as VR; f3, d3 = VR.f3, VR.d3
src = open(os.path.join(here, 'arr_ladder.py')).read(); src = src[:src.index('last = None')]; sys.argv = ['arr_ladder.py', '0', f'{unit}:sum']; E = {'__name__': 'ladder', '__file__': os.path.join(here, 'arr_ladder.py')}; exec(compile(src, 'ladder_prefix', 'exec'), E); X, data = E['X'], E['data']; G = X.G; un = E['E']['unit']; torch.set_grad_enabled(False); tell('loaded')
def sites(A, B, g32, rows): i = torch.cat([torch.cat([un(A['feat'][rows]), un(B['feat'][rows])], -1), torch.cat([un(g32[rows]), un(B['glob'][rows])], -1)[:, None]], 1); return i, torch.cat([B['mask'][rows], torch.ones(len(rows), 1, dtype=torch.bool)], 1)
gv = torch.load('data/react/graphs_vgx.pt', map_location='cpu', weights_only=False)['glob'].float(); A, B = G.sites('data/react/graphs_vgx.pt', 'data/react/crops_vgx.pt'), G.grid_sites('vgx', ('box', 'glob')); new = sites(A, B, gv, torch.arange(len(gv))); w, rc, stc, txc, ci = data.sets['test']; coco = sites(data.S['test']['g2'], data.S['test']['gd'], data.S['test']['g2']['glob'].float(), rc); w_, bk = data.S['bank'], torch.arange(1000); bank = sites(w_['g2'], w_['gd'], w_['g2']['glob'].float(), bk); tell('sites', new[0].shape, coco[0].shape)
I = json.load(open(O + 'items.json')); SETS = dict(new_colour=I['colour'], new_direction=I['direction'], old_colour=json.load(open('out/gg/arr/pairs_items.json'))['swap']); img = {int(k): int(v) for k, v in torch.load('data/react/img_vgx.pt', weights_only=False).items()}
def phrases(x, flip):
    if 'c' in x: c = x['c'][::-1] if flip else x['c']; return [f'{c[0]} {x["n"][0]}', f'{c[1]} {x["n"][1]}']
    a, b = x['n'][::-1] if flip else x['n']; return [a, b, x['p'], f'{a} {x["p"]} {b}']
voc = {}; ix = {n: torch.tensor([[[voc.setdefault(p, len(voc)) for p in phrases(x, fl)] for fl in (False, True)] for x in q]) for n, q in SETS.items()}; ph = {n: torch.tensor([[img[x['a']], img[x['b']]] for x in q]) for n, q in SETS.items()}
npu = lambda s: E['units'](s, None, 'triples') or ['a']; UC = [[E['clean'](u) or 'a' for u in npu(s)][:16] for s in stc]; vc = {}; ic = torch.full((len(UC), 16), -1); [ic.__setitem__((k, slice(0, len(us))), torch.tensor([vc.setdefault(u, len(vc)) for u in us])) for k, us in enumerate(UC)]; Zn, Zc = E['ctext'](list(voc)), E['ctext'](list(vc)); tell('phrases', len(voc), len(vc)); R, keepB = {}, []
for s in range(3):
    m = E['Net']().to(dev); m.load_state_dict(torch.load(f'{O}{unit}_reg_s{s}.weights.pt')); m.eval(); e = m.ls.exp().clamp(max=100); enc = lambda S: torch.cat([m.img(q.to(dev).flatten(0, 1)).view(len(q), 13, -1) for q in S[0].split(1024)]).masked_fill(~S[1].to(dev)[..., None], 0.); T = m.txt(Zn, torch.arange(len(voc), device=dev)[:, None]); V, M = enc(new), new[1].to(dev); perm = torch.randperm(len(V), generator=torch.Generator().manual_seed(s)).to(dev); C = {}
    for n in SETS:
        for how in ('best', 'mean', 'whole photo', 'another photo'):
            c = []
            for p, t in ((0, 0), (0, 1), (1, 0), (1, 1)):
                r = ph[n][:, p].to(dev); r = perm[r] if how == 'another photo' else r; q = torch.einsum('bsd,bkd->bsk', V[r], T[ix[n][:, t].to(dev)]); mk = M[r][..., None]; c.append(e * (q[:, 12] if how == 'whole photo' else (q * mk).sum(1) / mk.sum(1) if how == 'mean' else q.masked_fill(~mk, -9).amax(1)).sum(-1))
            C[n, how] = torch.stack(c, -1).float().cpu()
    keepB.append(C); torch.save({n: C[n, 'best'][None] for n in SETS}, f'{O}cells/late_{unit}_s{s}.pt'); TC = m.txt(Zc, torch.arange(len(vc), device=dev)[:, None])
    def cs(S):
        v, mk = enc(S), S[1].to(dev); U = torch.stack([(a @ TC.T).masked_fill(~k[:, None], -9).amax(0).half() for a, k in zip(v, mk)]); out = torch.empty(len(v), len(ic), device=dev)
        for a in range(0, len(ic), 4096): z = ic[a:a + 4096].to(dev); out[:, a:a + 4096] = e * (U[:, z.clamp(min=0).flatten()].view(len(v), *z.shape).float() * (z >= 0)).sum(-1)
        return out
    P, b = cs(coco), cs(bank); best = 0
    for lam in (0., .5, 1.): Q = P - lam * X.Bo.lme(b)[None]; R[f'coco s{s} lam {lam}'] = sum(X.recalls(X.ranks(Q, Q, ci)))
    tell('seed', s, 'COCO5k rsum, photo prior removed 0 / .5 / 1:', ['%.1f' % R[f'coco s{s} lam {l}'] for l in (0., .5, 1.)])
D = json.load(open(O + 'drop.json')); gone = set(map(int, D['near_coco'])); L = lambda n, k: np.stack([VR.both(torch.load(f'{O}cells/{n}_s{s}.pt')[k][0]) for s in range(3)])
for n, q in SETS.items():
    [x.setdefault('np', ' '.join(x['n'])) for x in q]; T_ = VR.Test(q, np.array([x['a'] not in gone and x['b'] not in gone and not x.get('mix') for x in q])); c = L('c256', n); print(f'\n{n}: C256 {f3(T_.est(c))}')
    for how in ('best', 'mean', 'whole photo', 'another photo'): v = np.stack([VR.both(C[n, how]) for C in keepB]); R[f'{n} {how}'] = [T_.est(v), T_.est(c, None, v)]; print(f'  {unit} weights, each phrase on: {how:14s} {f3(R[f"{n} {how}"][0])}   C256 minus this {d3(R[f"{n} {how}"][1])}')
json.dump(R, open(f'{O}late_{unit}.json', 'w'), indent=1); print('LATE DONE')
