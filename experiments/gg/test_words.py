"""words-first model: normalised, factorises, and matches a brute-force sum over all pointings"""
import collections, sys, os, itertools, math, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__)); import gg as G
torch.manual_seed(0); dev = 'cuda'; words = {'n': ['man', 'horse', 'hat', 'dog'], 'm': ['red', 'big', 'old'], 't': ['ride', 'on', 'wear']}; V = {k: G.Vocab(collections.Counter({w: 10 - i for i, w in enumerate(ws)}), 100) for k, ws in words.items()}; I = 3; G.NOBJ = 4
S = dict(feat=torch.randn(I, 4, 128), geom=torch.rand(I, 4, 6) * .4 + .3, mask=torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 0]]).bool(), glob=torch.randn(I, 128)); m = G.GG(V, 'gg', d=8, geo=True, grid='crop', words=True).to(dev).eval()
with torch.no_grad():
    m.A.copy_(torch.randn(32, 32) * 3); m.sg.copy_(torch.randn_like(m.sg) * 3); m.b_m.copy_(torch.randn_like(m.b_m)); m.b_n.copy_(torch.randn_like(m.b_n)); [q.mul_(8) for q in m.wp.parameters()]; m.wp.mod.copy_(torch.log_softmax(torch.randn_like(m.wp.mod) * 2, -1))
    s = m.image_state(S, torch.arange(I), dev); m.double(); torch.set_default_dtype(torch.float64); s = {k: v.double() if v.is_floating_point() else v for k, v in s.items()}; T = m.tables(s['phi']); W = m.wp; M = 6
    gm = (T['gm'][:, :, None] + W.mod[None, None] - T['zm'][..., None]).exp().sum(-1); print('sum over modifiers of p(m | noun, site): max error %.1e' % (gm - 1).abs().max())
    n = torch.arange(5, device=dev); a, b = (x.flatten() for x in torch.meshgrid(n, n, indexing='ij')); tk = torch.tensor([[1, 2] + [-1] * (G.TT - 2)], device=dev).expand(25, -1); print('role odds antisymmetric: max error %.1e' % (W.role(a, b, tk) + W.role(b, a, tk)).abs().max())
    c1 = dict(nouns=['man', 'horse', 'hat'], mods=[['big', 'old'], [], ['red']], frames=[(0, 'ride on', 1), (0, 'wear', 2)]); cap = [c.to(dev) for c in G.encode_all([c1] * I, V)]; io = torch.arange(I, device=dev); full = m.loglik(s, cap, io); m.photo_only = True; ph = m.loglik(s, cap, io); m.photo_only = False
    ni = [V['n'](w) for w in c1['nouns']]; tt = [[V['t'](w) for w in p.split()] for _, p, _ in c1['frames']]; pad = lambda t: torch.tensor(t + [-1] * (G.TT - len(t)), device=dev); L = [W.role(torch.tensor(ni[a], device=dev), torch.tensor(ni[b], device=dev), pad(t)).item() for (a, _, b), t in zip(c1['frames'], tt)]
    wd = sum(W.mod[ni[k], V['m'](w)].item() for k, ms in enumerate(c1['mods']) for w in ms) + sum(-math.log1p(math.exp(-l)) for l in L); print('score = words + photo: max error %.1e' % (full - ph - wd).abs().max()); e = [m.eta(s['chi'], pad(t)[None, None].expand(I, 1, -1))[:, 0] for t in tt]; mx = 0
    for i in range(I):
        ok = [j for j in range(M) if s['valid'][i, j]]; z = 0
        for J in itertools.product(ok, repeat=3):
            l = sum((s['logpi'][i, j] + T['n'][i, j, ni[k]]).item() + sum((W.mod[ni[k], V['m'](w)] + (T['gm'][i, j, V['m'](w)] - T['zm'][i, j, ni[k]] if j else 0.)).item() if j else W.mod[ni[k], V['m'](w)].item() for w in c1['mods'][k]) for k, j in enumerate(J))
            l += sum(sum(T['t'][i, J[a], J[b], t].item() for t in ts) + F.logsigmoid(L[f] + e[f][i, J[a]] - e[f][i, J[b]]).item() for f, ((a, _, b), ts) in enumerate(zip(c1['frames'], tt))); z += math.exp(l)
        mx = max(mx, abs(math.log(z) - full[i].item()))
    print('against the sum over all pointings: max error %.1e' % mx); assert mx < 1e-5 and (gm - 1).abs().max() < 1e-9 and (full - ph - wd).abs().max() < 1e-6, 'FAILED'
    assert not any(q.requires_grad for q in m.wp.parameters())
print('TEST WORDS OK')
