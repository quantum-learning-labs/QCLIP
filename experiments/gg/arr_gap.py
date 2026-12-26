"""Where does the word gap on natural pairs come from?  Both photos of a pair contain all words of the description, still C256 scores the words 2.6 bits apart.
 1. evidence of single words, bits = log2 p(word | photo) / p(word), on photos that contain them: quantiles; share of words with less than 1 bit (not seen)
 2. the gap between the two photos, split by the least visible word:  is it large because a word is missed on one photo?
 3. pairs grouped by where the model reads the two nouns: two different boxes on both photos | otherwise.  Signal, gap, and the two scores in each group.
   arr_gap.py <seeds>   -> out/gg/arr/gap.json"""
import json, math, os, sys, time, torch
seeds = [int(x) for x in sys.argv[1].split(',')]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); OUT = 'out/gg/arr/'; t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); two = math.log(2); sc = open(os.path.join(here, 'arr_score.py')).read(); import structure as ST; ST.set_lemmas(json.load(open('out/gg/lemmas.json')))
IA, IB = json.load(open(OUT + 'pairs_items.json')), json.load(open(OUT + 'pairs_rel_items.json')); TESTS = {'colour': IA['swap'], 'direction': IB['items']}; photos = sorted({x[k] for q in TESTS.values() for x in q for k in 'ab'}); row = {i: k for k, i in enumerate(photos)}; caps, at = [], {}
def cap(kind, x, flip):
    if kind == 'direction': n, p = x['n'][::-1] if flip else x['n'], x['p']; k = (*n, p); s = dict(nouns=list(n), mods=[[], []], frames=[(0, ' '.join(ST.lem(w, 'p') for w in p.split()), 1)])
    else: n, c = x['n'], x['c'][::-1] if flip else x['c']; k = (*n, *c); s = dict(nouns=list(n), mods=[[c[0]], [c[1]]], frames=[])
    if k not in at: at[k] = len(caps); caps.append(s)
    return at[k]
SW = {k: torch.tensor([[row[x['a']], row[x['b']], cap(k, x, False), cap(k, x, True)] for x in q]) for k, q in TESTS.items()}; GI = {k: torch.unique(torch.tensor([hash(x['g']) % (1 << 40) for x in q]), return_inverse=True)[1] for k, q in TESTS.items()}; win = lambda a, b: (a > b).float() + .5 * (a == b).float(); R = {}
def boot(v, g, n=2000): _, g = torch.unique(g, return_inverse=True); v = torch.zeros(int(g.max()) + 1).index_add_(0, g, v) / torch.bincount(g); z = v[torch.randint(len(v), (n, len(v)), generator=torch.Generator().manual_seed(0))].mean(1); return [v.mean().item(), z.quantile(.025).item(), z.quantile(.975).item()]
acc = {}
for seed in seeds:
    E = {'__name__': 'score', '__file__': os.path.join(here, 'arr_score.py')}; sys.argv = ['arr_score.py', str(seed)]; exec(compile(sc[:sc.index('n, md, _, tok, _ = data.enc')], 'score_prefix', 'exec'), E); X, G, data, rd, dev = E['X'], E['G'], E['data'], E['rd'], E['dev']; aro = X.Bo.imgmap('img_aro.pt'); rows = torch.tensor([aro[i] for i in photos]); S = data.S['test']['c256']; C = G.encode_all(caps, data.V); P = (X.cross(rd, S, rows, C) / two).cpu()
    n, m = C[0][:, :2], C[1][:, :2, 0]; site, ev = [], []
    for r in torch.arange(len(rows)).split(50):
        T = rd.state(S, rows[r]); lp = T['logpi'].masked_fill(~T['valid'], X.NEG); N = lp[..., None] + T['n']; ev.append(((torch.logsumexp(N, 1) - rd.lp0['n']) / two).cpu()); site.append(N.argmax(1).cpu())       # evidence and best site of every noun, read alone
        M = torch.logsumexp(lp[..., None] + T['m'], 1); ev[-1] = (ev[-1], ((M - rd.lp0['m']) / two).cpu())
    en, em, st = torch.cat([e[0] for e in ev]), torch.cat([e[1] for e in ev]), torch.cat(site); say('seed', seed, 'tables ready')
    for t, w in SW.items():
        a, b, x, y = w.T; words = [(en, n[x, 0]), (en, n[x, 1])] + ([(em, m[x, 0]), (em, m[x, 1])] if t == 'colour' else []); ea, eb = torch.stack([e[a, j] for e, j in words], 1), torch.stack([e[b, j] for e, j in words], 1); s = torch.stack([st[p, n[x, k]] for p in (a, b) for k in (0, 1)], 1); d = lambda i, j: (s[:, i] >= 2) & (s[:, j] >= 2) & (s[:, i] != s[:, j]); boxes = d(0, 1) & d(2, 3)
        o = dict(ea=ea, eb=eb, low=torch.minimum(ea, eb).min(1).values, gap=((P[a, x] - P[b, x] + P[a, y] - P[b, y]) / 2).abs(), sig=((P[a, x] - P[a, y]) + (P[b, y] - P[b, x])) / 2, both=win(P[a, x] + P[b, y], P[a, y] + P[b, x]), t2i=(win(P[a, x], P[b, x]) + win(P[b, y], P[a, y])) / 2, boxes=boxes, box1=(s >= 2).float().mean(1)); [acc.setdefault((t, k), []).append(v) for k, v in o.items()]
q = lambda v, p=(.1, .25, .5, .75, .9): ' '.join('%.1f' % v.flatten().quantile(z).item() for z in p)
for t in SW:
    A = {k: torch.stack(v) for (u, k), v in acc.items() if u == t}; g = GI[t]; nn = 2; print(f'\n== {t}: {len(g)} photo pairs'); e = torch.cat([A['ea'], A['eb']], 1); print('evidence of one word on a photo that contains it, bits, 10/25/50/75/90%: nouns', q(e[..., :nn]), '| under 1 bit %.2f' % (e[..., :nn] < 1).float().mean() + ('' if t != 'colour' else ' || colours ' + q(e[..., nn:]) + ' | under 1 bit %.2f' % (e[..., nn:] < 1).float().mean())); df = (A['ea'] - A['eb']); print('typical difference between the two photos for one word: nouns %.2f' % df[..., :nn].abs().mean() + ('' if t != 'colour' else ', colours %.2f' % df[..., nn:].abs().mean()) + ' | nouns read on a box: %.2f' % A['box1'].mean())
    R[t] = dict(noun_under_1_bit=(e[..., :nn] < 1).float().mean().item(), noun_gap=df[..., :nn].abs().mean().item(), on_box=A['box1'].mean().item(), groups={})
    if t == 'colour': R[t].update(colour_under_1_bit=(e[..., nn:] < 1).float().mean().item(), colour_gap=df[..., nn:].abs().mean().item())
    def group(name, mask):
        k = mask.float().sum(0); w = lambda v: (v * mask).sum(0)[k > 0] / k[k > 0]; o = {z: boot(w(A[z]), g[k > 0]) for z in ('both', 't2i')}; o.update(share=mask.float().mean().item(), signal=A['sig'][mask].mean().item(), gap=A['gap'][mask].mean().item()); R[t]['groups'][name] = o; print(f'{name:58s} share {o["share"]:.2f}  signal {o["signal"]:.2f} bits  gap {o["gap"]:.2f} bits  both ways %.3f [%.3f, %.3f]' % tuple(o['both']), ' photo for caption %.3f [%.3f, %.3f]' % tuple(o['t2i']))
    group('all', torch.ones_like(A['boxes'])); group('nouns on two different boxes, on both photos', A['boxes']); group('otherwise', ~A['boxes'])
    lo = A['low']; group('every word gets >= 1 bit on both photos', lo >= 1); group('some word gets < 1 bit on one of the photos', lo < 1); group('two boxes on both photos and every word >= 1 bit', A['boxes'] & (lo >= 1))
json.dump(R, open(OUT + 'gap.json', 'w'), indent=1); print('GAP DONE')
