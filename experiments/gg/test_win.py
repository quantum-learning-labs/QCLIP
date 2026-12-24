"""window sites: bounded sum = the full pair-table sum at k = M, a lower bound below it, monotone in k; window state = mean of the patches inside; how much is lost at k = 32 with a trained-like peaked pointer"""
import collections, sys, os, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__)); import gg as G
torch.manual_seed(0); dev = 'cuda'; words = {'n': ['man', 'horse', 'hat', 'dog', 'tree'], 'm': ['red', 'big'], 't': ['ride', 'on', 'wear']}; V = {k: G.Vocab(collections.Counter({w: 10 - i for i, w in enumerate(ws)}), 100) for k, ws in words.items()}
I = 3; S = dict(feat=torch.randn(I, G.NOBJ, 128).half(), geom=torch.rand(I, G.NOBJ, 6), mask=torch.rand(I, G.NOBJ) > .4, glob=torch.randn(I, 128).half(), grid=torch.randn(I, 14, 14, 128).half())
m = G.GG(V, 'gg', d=16, geo=True, grid='win').to(dev).double().eval(); W = G.windows(); print('windows', len(W))
with torch.no_grad(): m.A.copy_(torch.randn(32, 32) * 3); m.sg.copy_(torch.randn_like(m.sg) * 3)
S = {k: v.double() if v.is_floating_point() else v for k, v in S.items()}; _f = torch.Tensor.float; torch.Tensor.float = torch.Tensor.double           # exact check in double precision
ss = [dict(nouns=['man', 'horse', 'hat', 'tree'], mods=[['big'], [], ['red'], ['big']], frames=[(0, 'ride on', 1), (0, 'wear', 2)]), dict(nouns=['dog', 'tree'], mods=[[], ['big']], frames=[]), dict(nouns=['horse', 'dog', 'man'], mods=[[], [], []], frames=[(1, 'on', 0), (2, 'ride', 1)])]
C = [c.to(dev) for c in G.encode_all(ss, V)]; io = torch.arange(3, device=dev)
with torch.no_grad():
    st = m.image_state(S, torch.arange(3), dev); M = st['phi'].shape[1]; m.grid = 'det'; full = m.loglik(st, C, io); m.grid = 'win'; L = {}
    for k in (1, 4, 16, 32, 64, 128, M): m.topk = k; L[k] = m.loglik(st, C, io); print('k', k, 'log p lost', [round(x, 4) for x in (full - L[k]).tolist()])
    assert (L[M] - full).abs().max() < 1e-9, (L[M] - full); v = torch.stack(list(L.values())); assert (v.diff(dim=0) >= -1e-9).all(); print('k = M equals the full sum to %.0e; lower bound, monotone' % (L[M] - full).abs().max())
    j = [i for i, w in enumerate(W.tolist()) if (w[2] - w[0]) > .3][5]; x0, y0, x1, y1 = W[j].tolist(); n = 140; q = torch.zeros(128, dtype=torch.double); c = 0
    for a in range(n):
        for b in range(n):
            yy, xx = (a + .5) / n, (b + .5) / n
            if y0 <= yy <= y1 and x0 <= xx <= x1: q += S['grid'][0, int(yy * 14), int(xx * 14)]; c += 1
    d = (m.win_w[j].cpu() @ S['grid'][0].flatten(0, 1) - q / c).abs().max(); assert d < .05, d; print('window pooling ok'); print('TEST WIN OK')
