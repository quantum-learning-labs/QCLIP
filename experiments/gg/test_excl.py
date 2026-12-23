"""checks for co-argument exclusion (GG excl): exact sum = brute force; swap leaves the filter probability unchanged; swap decision / role gradient identities.  GPU, seconds."""
import itertools, collections, sys, os, importlib.util, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__)); import gg as G
torch.manual_seed(0); dev = 'cuda'
words = {'n': ['man', 'horse', 'dog', 'hat', 'field'], 'm': ['red', 'big', 'old'], 't': ['ride', 'on', 'near', 'wear']}
V = {k: G.Vocab(collections.Counter({w: 10 - i for i, w in enumerate(ws)}), 100) for k, ws in words.items()}
I = 3; S = dict(feat=torch.randn(I, G.NOBJ, 512).half(), geom=torch.rand(I, G.NOBJ, 6), mask=torch.zeros(I, G.NOBJ, dtype=torch.bool), glob=torch.randn(I, 512).half())
S['geom'][..., 2:4] = S['geom'][..., 2:4] * .6 + .2; S['geom'][:, 1, :4] = S['geom'][:, 0, :4]; S['mask'][:, :4] = True     # boxes 0 and 1 coincide
caps = [dict(nouns=['man', 'horse', 'hat'], mods=[['old'], ['big', 'red'], []], frames=[(0, 'ride', 1), (0, 'wear', 2)]), dict(nouns=['dog', 'field'], mods=[[], []], frames=[(0, 'on', 1)]),
        dict(nouns=['man', 'dog', 'field'], mods=[['big'], [], []], frames=[]), dict(nouns=['man', 'dog', 'field', 'hat'], mods=[[], [], ['old'], ['red']], frames=[(0, 'near', 1), (1, 'on', 2)])]
def model(excl):
    torch.manual_seed(1); m = G.GG(V, 'gg', d=8, excl=excl).double().to(dev)
    with torch.no_grad(): m.A.copy_(torch.randn(8, 8)); m.sg.copy_(torch.randn_like(m.sg)); m.sal.weight.mul_(5)
    return m.eval()
D_ = {k: (v.double() if v.is_floating_point() else v) for k, v in S.items()}
m = model(True)
_f = torch.Tensor.float; torch.Tensor.float = lambda t: t.double()       # run image_state in double
st = m.image_state(D_, torch.arange(I), dev)
print('exclusion matrix has -inf on coinciding boxes', bool((st['lx'][:, 2, 3] <= -1e3).all()), '| null never excluded', bool((st['lx'][:, 0] == 0).all()))
err = 0; T = m.tables(st['phi']); M = st['phi'].shape[1]
with torch.no_grad():
    for i in range(I):
        for s in caps:
            c = [x.to(dev) for x in G.encode_all([s], V)]; got, lz = m.loglik(st, c, torch.tensor([i], device=dev), return_logZ=True); e = m.eta(st['phi'][i:i + 1], c[3])[0]; num, z = [], []
            for asg in itertools.product([j for j in range(M) if st['valid'][i, j]], repeat=len(s['nouns'])):
                w = sum(st['logpi'][i, j] for j in asg) + sum(st['lx'][i, asg[a], asg[b]] for a, _, b in s['frames']); z.append(w)
                w = w + sum(T['n'][i, j, c[0][0, k]] + sum(T['m'][i, j, q] for q in c[1][0, k] if q >= 0) for k, j in enumerate(asg))
                for f, (a, _, b) in enumerate(s['frames']): w = w + sum(T['t'][i, asg[a], asg[b], t] for t in c[3][0, f] if t >= 0) + F.logsigmoid(e[f, asg[a]] - e[f, asg[b]])
                num.append(w)
            err = max(err, abs(torch.logsumexp(torch.stack(num), 0) - torch.logsumexp(torch.stack(z), 0) - got[0]).item(), abs(torch.logsumexp(torch.stack(z), 0) - lz[0]).item())
print('max |sum-product - brute force| %.1e' % err); assert err < 1e-8
# swap: filter probability equal; P - Q = sum_{a<b} (N_ab - N_ba) tanh(D_ab / 2)
s, q = caps[1], dict(caps[1], frames=[(1, 'on', 0)]); C, Q = ([x.to(dev) for x in G.encode_all([z], V)] for z in (s, q)); io = torch.zeros(1, dtype=torch.long, device=dev)
for ex in (False, True):
    mm = model(ex); st = mm.image_state(D_, torch.arange(I), dev); T = mm.tables(st['phi']); lp, ln = mm.loglik(st, C, io), mm.loglik(st, Q, io)
    u = [st['logpi'][0] + T['n'][0, :, C[0][0, k]] for k in (0, 1)]; N = (u[0][:, None] + u[1][None] + T['t'][0, :, :, C[3][0, 0, 0]] + (st['lx'][0] if ex else 0)).masked_fill(~(st['valid'][0][:, None] & st['valid'][0][None]), -1e4).exp()
    e = mm.eta(st['phi'][:1], C[3])[0, 0]; D = e[:, None] - e[None]; lz = mm.loglik(st, C, io, return_logZ=True)[1] if ex else torch.zeros(1, device=dev); iu = torch.triu_indices(M, M, 1)
    lhs = (lp.exp() - ln.exp()) * lz.exp(); rhs = ((N - N.t()) * torch.tanh(D / 2))[iu[0], iu[1]].sum(); print('excl', ex, 'decision identity error (relative) %.1e' % (abs(lhs - rhs) / abs(rhs)).item(), 'filter success p0 %.3f' % lz.exp().item())
    dl = torch.zeros(M, M, device=dev, dtype=torch.double, requires_grad=True); s_ = D + dl.triu(1) - dl.triu(1).t(); P = (N * torch.sigmoid(s_)).sum(); g = torch.autograd.grad(P.log(), dl)[0]; sg = torch.sigmoid(D)
    print('   role-gradient identity error %.1e' % (g - ((N - N.t()) * sg * (1 - sg) / P)).triu(1).abs().max().item())
print('TESTS OK')
