"""CPU, post hoc: direction by model version on the part of the word-free test where both directions are really used (rarer direction >= 30% as common as the other, predicate not 'on'); + words-only bits, same estimator for direction and attributes"""
import json, torch, collections, math, pickle
P = torch.load('out/gg/probe/data.pt', weights_only=False); art = lambda p: ' '.join(w for w in p.split() if w not in ('the', 'a', 'an')); N = collections.Counter(); key = collections.defaultdict(list)
for a, b, p, s, o, i in P['rel']: N[(art(p), s, o)] += 1; key[(i, art(p))].append((s, o))
W = {}; A = json.load(open('out/gg/probe/whole_gg_e30d64_s0.json')); W.update(A['W'])
for h in ('gd', 'hc', 'hd', 'hw'): W.update(json.load(open(f'out/gg/probe/whole_{h}_e30d64_s0.json'))['W'])
r = torch.tensor([max(min(N[(p, s, o)], N[(p, o, s)]) / max(N[(p, s, o)], N[(p, o, s)]) for s, o in key[(i, p)]) for i, p in zip(A['img'], A['pred'])]); on = torch.tensor([p == 'on' for p in A['pred']]); m = (r >= .3) & ~on; cl = torch.tensor(A['img']); print('items', int(m.sum()), collections.Counter(p for p, k in zip(A['pred'], m.tolist()) if k).most_common(5))
def boot(x):
    u, inv = torch.unique(cl[m], return_inverse=True); s = torch.zeros(len(u)).index_add_(0, inv, x[m]); c = torch.zeros(len(u)).index_add_(0, inv, torch.ones(int(m.sum()))); q = torch.randint(len(u), (3000, len(u)), generator=torch.Generator().manual_seed(0)); b = s[q].sum(1) / c[q].sum(1); return '%.3f [%.3f, %.3f]' % (x[m].mean(), b.quantile(.025), b.quantile(.975))
f = lambda p, k: torch.stack([torch.tensor(W[f'{p}_e30d64_s{s}|{k}']) for s in range(3)]).mean(0); print('CLIP', boot(torch.tensor(W['clip|free']))); [print(n, 'whole photo', boot(f(p, 'free')), ' true boxes', boot(f(p, 'true')), ' | whole - G2', boot(f(p, 'free') - f('g2', 'free')), ' true - G2', boot(f(p, 'true') - f('g2', 'true'))) for n, p in (('A ', 'gg'), ('B ', 'rw'), ('G2', 'g2'), ('GD', 'gd'), ('HC', 'hc'), ('HD', 'hd'), ('HW', 'hw'))]
SYM = {'near', 'next to', 'beside', 'with', 'and', 'by', 'touching', 'close to', 'around', 'along', 'at', 'of', 'against', 'besides', 'alongside', 'in', 'have', 'has', 'are', 'is', 'together', 'talking to', 'facing'}
for nm, caps in (('COCO', [s for ss in pickle.load(open('out/gg/struct.pkl', 'rb'))['train'] for s in ss]), ('VG region text', [x[1] for x in pickle.load(open('out/gg/reg/regions.pkl', 'rb'))])):
    fr = [(p, s['nouns'][a], s['nouns'][b]) for s in caps for a, p, b in s['frames'] if p not in SYM and s['nouns'][a] != s['nouns'][b]]; J = collections.Counter(fr); Su = collections.Counter((p, a) for p, a, b in fr); Ob = collections.Counter((p, b) for p, a, b in fr); h = w = 0
    for p, a, b in fr:   # leave-one-out counts, backing off from the pair to each noun's own role preference
        l0 = math.log((Su[(p, a)] - .9) * (Ob[(p, b)] - .9)) - math.log((Ob[(p, a)] + .1) * (Su[(p, b)] + .1)); pb = 1 / (1 + math.exp(-l0)); q = (J[(p, a, b)] - 1 + 2 * pb) / (J[(p, a, b)] - 1 + J[(p, b, a)] + 2); h -= math.log2(q); w += q > .5
    print(f'{nm}: direction, words only: {h / len(fr):.3f} bits left, {w / len(fr):.3f} right  (n {len(fr)})')
