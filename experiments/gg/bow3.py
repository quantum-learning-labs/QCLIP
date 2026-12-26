"""Paired test: C128 / S / C64 against the word list with the same inputs (bow2.py), all scored by dials.py's protocol (same val photos, CLIP calibration, fusion weights, photo bootstrap).
Word list with 512 (as before), 1024 and 2048 hidden units, 3 seeds each.   -> out/gg/board/bow3_*.pt, bow3.json"""
import os, sys, json, math, random, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.argv = ['dials.py', 'none']
import dials as X
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bow2.py')).read(); B = {'__name__': 'bow2', '__file__': os.path.abspath(__file__)}
exec(compile(src[:src.index('# ---------------- train and score')], 'bow2_prefix', 'exec'), B)
data = X.Data(['g2', 'gd']).clip(); dev = X.dev; Bow, pack, unit = B['Bow'], B['pack'], B['unit']; B['GL'] = B['X_']['both']; O = X.Bo.OUT; CAP = {k: [c.to(dev) for c in pack(v[2])] for k, v in data.sets.items()}
# whole-photo inputs of the bank and of each caption set
inp = lambda where, rows: torch.cat([unit(data.S[where]['g2']['glob'][rows]), unit(data.S[where]['gd']['glob'][rows])], -1).to(dev)
@torch.no_grad()
def scores(m, name):
    where, rows = data.sets[name][:2]; C = CAP[name]
    sc = lambda T: torch.stack([sum((T[h][j][C[h].clamp(min=0)] * (C[h] >= 0)).sum(1) for h in range(3)) for j in range(len(T[0]))])
    b = sc(m.tables(inp('bank', torch.arange(1000)))); L = sc(m.tables(inp(where, rows))); return L - X.Bo.lme(b)[None]
ci = data.sets['test'][4]; bags = {}
for width in (512, 1024, 2048):
    B['Bow'] = lambda w=width: Bow(w); bags[width] = []
    for seed in range(3):
        f = f'{O}bow3_{width}_s{seed}.pt'
        if not os.path.exists(f):
            torch.manual_seed(seed); random.seed(seed); m = B['train_bow'](); pv, pt = scores(m, 'val'), scores(m, 'test'); w = data.weight('val', pv)
            torch.save(dict(alone=X.ranks(pt, pt, ci), fused=X.ranks(*[data.C['val']['test'] + w * pt] * 2, ci), w=w, val=X.rsum(X.ranks(pv, pv, data.sets['val'][4])), ci=ci.cpu()), f)
        r = torch.load(f, weights_only=False); bags[width].append(r); X.say('word list', width, seed, 'alone %.1f fused %.1f w %s val %.1f' % (X.rsum(r['alone']), X.rsum(r['fused']), r['w'], r['val']))
meas = lambda q: {k: X.rank_measure([x[k] for x in q], q[0]['ci']) for k in ('alone', 'fused')}; out = {}
bag = {w: meas(q) for w, q in bags.items()}
for w in bag: print(f'word list {w}: ' + '  '.join(f'{k} %.1f [%.1f, %.1f]' % X.boot(v) for k, v in bag[w].items()))
print('best word list on val:', max(bags, key=lambda w: sum(r['val'] for r in bags[w])))
for fam in ('c64', 'sreg', 'c128', 'c256'):
    best = X.choose(fam)[0]['rsum', 'any']
    for n in ('today', best):
        q = meas([X.load(f'{X.OUT}test_{X.run_name(fam, s)}_{n}.pt') for s in X.SEEDS])
        for w in bag:
            d = out[f'{fam} {n} - bag{w}'] = {k: X.boot(X.minus(q[k], bag[w][k])) for k in q}; print(f'{fam} ({n}) - word list {w}: ' + '  '.join(f'{k} %+.1f [%+.1f, %+.1f]' % v for k, v in d.items()))
json.dump(out, open(O + 'bow3.json', 'w'), indent=1); print('BOW3 DONE')
