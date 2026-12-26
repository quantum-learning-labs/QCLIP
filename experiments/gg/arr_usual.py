"""Typical or read from the photo?  The questions of arr_who.py split by what language alone would guess: p = GPT-2's probability (fine-tuned on COCO captions) of the real caption against the rearranged one.
 p < .5    language picks the WRONG arrangement: a reader that only knows what is typical fails here
For every group: how often a reader prefers the real caption on the right photo, on photos matched for word fit, and how often the right photo beats a matched one.   -> out/gg/arr/usual.json"""
import os, sys, json, torch
here = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(here, 'arr_who.py')).read(); pre = src[:src.index('m = X.margin(')]; a = "at.append((float(fit[j] - fit[r]), kind == 'holder'))"; assert pre.count(a) == 1
sys.argv = ['arr_who.py', '0']; E = {'__name__': 'who', '__file__': os.path.join(here, 'arr_who.py')}; exec(compile(pre.replace(a, 'at.append((c, g + 1))'), 'who_prefix', 'exec'), E); q = torch.tensor(E['at']).view(-1, 9, 2)[:, 0]; L = torch.load('out/gg/arr/lm.pt', weights_only=False)['five']
p = torch.sigmoid(L[q[:, 0], 0] - L[q[:, 0], q[:, 1]]); assert not p.isnan().any(); w = lambda x: (x > 0).float() + .5 * (x == 0).float(); g = torch.Generator().manual_seed(0); R = {}; Z = [torch.load(f'out/gg/arr/who_s{s}.pt', weights_only=False) for s in (0, 1, 2) if os.path.exists(f'out/gg/arr/who_s{s}.pt')]; h = Z[0]['holder']; ok = Z[0]['dfit'][:, 5:].abs() < 1; assert len(h) == len(p)
def ci(v): b = torch.stack([v[torch.randint(len(v), (len(v),), generator=g)].mean() for _ in range(1000)]); return '%.3f [%.3f, %.3f]' % (v.mean(), b.quantile(.025), b.quantile(.975))
print('GPT-2 prefers the real caption: holder %.3f, direction %.3f' % ((p[h] > .5).float().mean(), (p[~h] > .5).float().mean()))
for kind, sel in (('holder', h), ('direction', ~h)):
    for lo, hi in ((0, .5), (.5, .9), (.9, .99), (.99, 1.01)):
        s = sel & (p >= lo) & (p < hi); r = R[f'{kind}, language {lo}-{min(hi, 1)}'] = dict(n=int(s.sum()), share=(s.sum() / sel.sum()).item())
        for name, xs in (('BLIP', [Z[0]['blip']]), ('C256', [z['c256'] for z in Z])):
            right = torch.stack([w(x[s][:, 0]) for x in xs]).mean(0); rnd = torch.stack([w(x[s][:, :1] - x[s][:, 1:5]).mean(1) for x in xs]).mean(0); o = ok[s]; keep = o.any(1); mt = torch.stack([(w(x[s][:, :1] - x[s][:, 5:]) * o).sum(1) / o.sum(1).clamp(min=1) for x in xs]).mean(0)[keep]; oth = torch.stack([(w(x[s][:, 5:]) * o).sum(1) / o.sum(1).clamp(min=1) for x in xs]).mean(0)[keep]; r[name] = dict(right=right.mean().item(), matched_other=oth.mean().item(), beats_lookalike=rnd.mean().item(), beats_matched=mt.mean().item())
            print(f'{kind:9s} language p in [{lo}, {min(hi, 1)}]  n {int(s.sum()):5d}  {name:5s} real caption preferred: right photo {ci(right)}, matched photo {ci(oth)} | right beats look-alike {ci(rnd)}, beats matched {ci(mt)}')
json.dump(R, open('out/gg/arr/usual.json', 'w'), indent=1); print('USUAL DONE')
