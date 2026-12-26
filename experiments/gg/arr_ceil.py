"""On BLIP's reading of the words (arr_blip.py): what would a PERFECT reader of the arrangement still add?  Same simulation as arr_score.py, on the 4,000 queries and their 32 candidates, against the same on C256's words.
A wrong candidate shows the caption's arrangement with probability p(arrangement | words); otherwise it is ruled out.   -> out/gg/arr/ceil.json"""
import os, sys, json, math, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = ['arr_blip.py', 'none']; import arr_blip as AB
OUT = 'out/gg/arr/'; D = torch.load(OUT + 'blip.pt', weights_only=False); Q = torch.load(OUT + 'guess.pt', weights_only=False); ppl = json.load(open(OUT + 'people.json')); n = Q['n']; sh = {k: max(0., v['kappa']) for k, v in ppl.items()}; share = dict(holder=sh['holder'], direction=sh['direction'], pair=max(sh['starts from'], sh['ends at']))
lists = {k: (torch.tensor([c for c, _ in Q[k]]), torch.tensor([p for _, p in Q[k]]).clamp(min=1e-4).log()) for k in ('holder', 'direction', 'pair')}; g = torch.Generator().manual_seed(0); R = {}
if os.path.exists(OUT + 'lm.pt'): lm = torch.load(OUT + 'lm.pt', weights_only=False)['lp']; [lists.__setitem__(k + ' (GPT-2)', (torch.tensor([c for c, q in lm if q == k]), torch.tensor([v for (c, q), v in lm.items() if q == k]))) for k in ('holder', 'direction')]; [share.__setitem__(k + ' (GPT-2)', share[k]) for k in ('holder', 'direction')]
own1 = D['photos'] == D['own'][:, None]; sides = {'photo for caption': (D['w1'], D['s1'], own1, D['qc'][:, None].expand(-1, AB.K)), 'caption for photo': (D['w2'], D['s2'], D['own2'], D['caps'])}
def hits(z, Y): best = z.masked_fill(~Y, -1e9).max(1).values; rk = (z > best[:, None]).sum(1).float() + 1e3 * (~Y.any(1)).float(); return torch.stack([(rk < k).float() for k in (1, 5, 10)], 1) * 100
base, tot = {}, {}
for side, (w, s, Y, cap) in sides.items():
    sym, _ = AB.feats(w, s); folds = torch.randint(4, (len(w),), generator=g); base[side] = {'C256 words': w, 'BLIP words': AB.ranker(sym, Y, folds)}
for src in ('C256 words', 'BLIP words'):
    b = {side: hits(base[side][src], sides[side][2]) for side in sides}; R[src] = dict(rsum=sum(x.mean(0).sum().item() for x in b.values())); print(f'{src}: rsum on these candidates %.1f  (photo for caption %.1f, caption for photo %.1f)' % (R[src]['rsum'], *[x.mean(0).sum().item() for x in b.values()]))
    for name, kinds, vis in (('holder + direction, all visible', ('holder', 'direction'), False), ('holder + direction, visible as often as people agree', ('holder', 'direction'), True), ('everything, all visible', ('holder', 'direction', 'pair'), False), ('everything, visible as often as people agree', ('holder', 'direction', 'pair'), True)) + ((('GPT-2 guess: holder + direction, all visible', ('holder (GPT-2)', 'direction (GPT-2)'), False), ('GPT-2 guess: holder + direction, visible as often as people agree', ('holder (GPT-2)', 'direction (GPT-2)'), True)) if 'holder (GPT-2)' in lists else ()):
        d = {side: 0. for side in sides}
        for _ in range(6):
            lp = torch.zeros(n)
            for k in kinds: c, l = lists[k]; on = torch.rand(len(c), generator=g) < (share[k] if vis else 1.); lp.index_add_(0, c[on], l[on])
            for side, (w, s, Y, cap) in sides.items(): l = lp[cap]; z = base[side][src]; z = z + torch.where((torch.rand(z.shape, generator=g) < l.exp()) | Y, -l, torch.full_like(l, -60.)); d[side] = d[side] + (hits(z, Y) - b[side]) / 6
        x = [v.sum(1) for v in d.values()]; bs = torch.stack([sum(v[torch.randint(len(v), (len(v),), generator=g)].mean() for v in x) for _ in range(1000)]); m = sum(v.mean().item() for v in x); R[f'{src}, {name}'] = dict(gain=m, ci=[bs.quantile(.025).item(), bs.quantile(.975).item()], sides=[v.mean().item() for v in x], R1=[v[:, 0].mean().item() for v in d.values()]); print(f'   perfect reader, {name:66s} gain %+.1f [%+.1f, %+.1f]   (%+.1f / %+.1f; R@1 %+.1f / %+.1f)' % (m, *R[f'{src}, {name}']['ci'], *R[f'{src}, {name}']['sides'], *R[f'{src}, {name}']['R1']))
for src in ('C256 words', 'BLIP words'):                                                       # one bit = every wrong candidate dropped with probability 1/2
    v = sum((hits(base[side][src].masked_fill((torch.rand(Y.shape, generator=g) < .5) & ~Y, -1e6), Y) - hits(base[side][src], Y)).mean(0).sum().item() / 20 for side, (w, s, Y, cap) in sides.items() for _ in range(20)); R[f'{src}, one bit'] = v; print(f'{src}: one more bit of any kind is worth %+.1f' % v)
    for side, (w, s, Y, cap) in sides.items(): z = base[side][src]; b = z.masked_fill(~Y, -1e9).max(1).values; r = ((z > b[:, None]).sum(1).float() + 1e3 * (~Y.any(1)).float()); print(f'   {side}: right one first %.1f%%, second to tenth %.1f%%, lower or not among the 32 %.1f%%' % tuple(100 * x for x in ((r < 1).float().mean().item(), ((r >= 1) & (r < 10)).float().mean().item(), (r >= 10).float().mean().item())))
json.dump(R, open(OUT + 'ceil.json', 'w'), indent=1); print('CEIL DONE')
