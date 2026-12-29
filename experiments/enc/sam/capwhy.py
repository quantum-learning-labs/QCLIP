"""Two interventions on the caption cell: weak_CG.pt, weak_VP.pt (reports/2026-12-29_weak_pair.md)"""
import torch, collections, random
S = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; c, v = torch.load(S + 'weak_CL.pt'), torch.load(S + 'weak_rows.pt'); assert torch.equal(c['rows'], v['rows']); n = len(c['f1']); tc, tv = c['triple'].tolist(), v['triple'].tolist(); rng = random.Random(0)
noun = [{x for t in f for x in tv[t][:2]} for f in v['f1']]; cg = [[t for t in f if tc[t][0] in noun[i] and tc[t][1] in noun[i]] for i, f in enumerate(c['f1'])]; print('caption facts with both nouns among the labelled objects: %.3f' % (sum(map(len, cg)) / sum(map(len, c['f1']))), 'per photo %.2f' % (sum(map(len, cg)) / n), 'photos left', sum(bool(f) for f in cg))
P = lambda T, F_: collections.Counter(tuple(T[t][2:]) for f in F_ for t in f); pc, pv = P(tc, c['f1']), P(tv, v['f1']); nc, nv = sum(pc.values()), sum(pv.values()); w = {p: (pc[p] / nc) / (pv[p] / nv) for p in pv}; tvd = lambda a, b: sum(abs(a[p] / sum(a.values()) - b[p] / sum(b.values())) for p in set(a) | set(b)) / 2
lo, hi = 1e-3, 10.
for _ in range(40): m = (lo * hi) ** .5; k = sum(q * min(1, m * w[p]) for p, q in pv.items()) / n; lo, hi = (m, hi) if k < 5 else (lo, m)
vp = [[t for t in f if rng.random() < m * w[tuple(tv[t][2:])]] for f in v['f1']]; print('VG facts kept per photo %.2f' % (sum(map(len, vp)) / n), 'photos left', sum(bool(f) for f in vp), '| predicate distance to the captions: before %.2f after %.2f' % (tvd(pv, pc), tvd(P(tv, vp), pc)))
import sys; sys.path.insert(0, '/cs/research/pplv/comp_bridge/qclip_wt/enc/experiments/enc/sam')
for k, o, f in (('CG', c, cg), ('VP', v, vp)): torch.save(dict(o, f1=f, f2=[[] for _ in f]), f'{S}weak_{k}.pt')
print('CAPWHY DONE')
