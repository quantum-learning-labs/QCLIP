"""geometry-only role register: exact sum = brute force; crops cannot reach the role score; positions can; old models unchanged is covered by test_gg.py"""
import itertools, collections, sys, os, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__)); import gg as G
torch.manual_seed(0); dev = 'cuda'; words = {'n': ['man', 'horse', 'hat'], 'm': ['red', 'big'], 't': ['ride', 'on', 'wear']}; V = {k: G.Vocab(collections.Counter({w: 10 - i for i, w in enumerate(ws)}), 100) for k, ws in words.items()}
S = dict(feat=torch.randn(2, G.NOBJ, 512).half(), geom=torch.rand(2, G.NOBJ, 6), mask=torch.zeros(2, G.NOBJ, dtype=torch.bool), glob=torch.randn(2, 512).half()); S['mask'][:, :4] = True
m = G.GG(V, 'gg', d=16, geo=True).to(dev).eval()
with torch.no_grad(): m.A.copy_(torch.randn(32, 32) * 3); m.sg.copy_(torch.randn_like(m.sg) * 3)
s = dict(nouns=['man', 'horse', 'hat'], mods=[['big'], [], ['red']], frames=[(0, 'ride', 1), (0, 'wear', 2)]); C = [c.to(dev) for c in G.encode_all([s], V)]; io = torch.zeros(1, dtype=torch.long, device=dev); st = m.image_state(S, torch.arange(2), dev); T = m.tables(st['phi']); e = m.eta(st['chi'][:1], C[3])[0]; tot = []
for a in itertools.product([j for j in range(st['phi'].shape[1]) if st['valid'][0, j]], repeat=3):
    w = sum(st['logpi'][0, j] + T['n'][0, j, C[0][0, k]] + sum(T['m'][0, j, q] for q in C[1][0, k] if q >= 0) for k, j in enumerate(a))
    for f, (x, _, y) in enumerate(s['frames']): w = w + sum(T['t'][0, a[x], a[y], t] for t in C[3][0, f] if t >= 0) + F.logsigmoid(e[f, a[x]] - e[f, a[y]])
    tot.append(w)
d = abs(torch.logsumexp(torch.stack(tot), 0) - m.loglik(st, C, io)[0]).item(); print('sum-product vs brute force %.1e' % d); assert d < 1e-4
S2 = dict(S, feat=torch.randn_like(S['feat'].float()).half(), glob=torch.randn(2, 512).half()); q = m.eta(m.image_state(S2, torch.arange(2), dev)['chi'][:1], C[3])[0]; assert torch.equal(q, e); print('new crops: role scores identical')
S3 = dict(S, geom=1 - S['geom']); q = m.eta(m.image_state(S3, torch.arange(2), dev)['chi'][:1], C[3])[0]; assert (q - e).abs().max() > 1e-2; x = torch.cat([F.normalize(S['feat'][:1].float(), dim=-1), S['geom'][:1]], -1).to(dev); assert torch.allclose(m.role_state(x), st['chi'][:1, 2:], atol=1e-5); print('TEST GEO OK')
