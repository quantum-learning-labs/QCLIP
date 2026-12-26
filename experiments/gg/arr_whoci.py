"""Intervals for arr_who.py: on photos whose words fit equally well (within 1 logit of BLIP's best score), is the right photo told apart by the arrangement?  Bootstrap over questions; three seeds of C256.   -> out/gg/arr/who_ci.json"""
import json, os, torch
w = lambda x: (x > 0).float() + .5 * (x == 0).float(); g = torch.Generator().manual_seed(0); R = {}; Z = {s: torch.load(f'out/gg/arr/who_s{s}.pt', weights_only=False) for s in (0, 1, 2) if os.path.exists(f'out/gg/arr/who_s{s}.pt')}
def ci(v, k):           # v [Q] sum of wins, k [Q] number of pairs
    keep = k > 0; v, k = v[keep], k[keep]; b = torch.stack([(lambda i: v[i].sum() / k[i].sum())(torch.randint(len(v), (len(v),), generator=g)) for _ in range(2000)]); return [round(x, 4) for x in ((v.sum() / k.sum()).item(), b.quantile(.025).item(), b.quantile(.975).item())]
for name in ('holder', 'direction'):
    for kind in ('random look-alikes', 'word fit within 1', 'word fit within 0.3'):
        def one(x, z):
            sel = z['holder'] if name == 'holder' else ~z['holder']; m = x[sel]
            if kind == 'random look-alikes': q = w(m[:, :1] - m[:, 1:5]); return q.sum(1), torch.full((len(q),), 4.)
            ok = z['dfit'][sel][:, 5:].abs() < (1 if kind.endswith('1') else .3); q = w(m[:, :1] - m[:, 5:]); return (q * ok).sum(1), ok.sum(1).float()
        z0 = Z[0]; R[f'{name}, {kind}'] = dict(BLIP=ci(*one(z0['blip'], z0)), C256={s: ci(*one(z['c256'], z)) for s, z in Z.items()}, pairs=int(one(z0['blip'], z0)[1].sum())); v = [one(z['c256'], z) for z in Z.values()]; R[f'{name}, {kind}']['C256 all seeds'] = ci(sum(a for a, _ in v) / len(v), v[0][1]); print(f'{name:10s} {kind:20s}', R[f'{name}, {kind}'])
json.dump(R, open('out/gg/arr/who_ci.json', 'w'), indent=1); print('CI DONE')
