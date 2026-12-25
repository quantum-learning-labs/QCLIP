"""Tests of dials.py on trained models and real val photos:  test_dials.py [run seed]   (needs out/gg/dials/val.pt)"""
import os, pickle, random, sys
import torch, torch.nn.functional as F

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dials as X
G, Bo, dev = X.G, X.Bo, X.dev


@torch.no_grad()
def check(fam, val, V):
    m = Bo.load(X.run_name(fam, SEED), V); S = val[fam]; rows = torch.arange(24)
    st = m.image_state(S, torch.arange(400), dev); chi = st['chi'][:, 2:][st['valid'][:, 2:]]
    rd = X.Reader(m, chi.t() @ chi / len(chi)); caps = [s for ss, _ in val['caps'][:300] for s in ss]
    C = G.encode_all(random.Random(0).sample(caps, 600), V); I = torch.randint(24, (600,), generator=torch.Generator().manual_seed(0))
    cap, preds = X.pack(C); ones = lambda lp: (lp.double().exp().sum(-1) - 1).abs().max().item()

    # 1. today = the model's own log likelihood (paired and as a matrix)
    own = m.loglik(m.image_state(S, rows, dev), [c.to(dev) for c in C], I.to(dev))
    mine = X.loglik(rd, rd.state(S, rows), cap, preds, I.to(dev)); e1 = (own - mine).abs().max().item()
    L = X.cross(rd, S, rows, C, ib=7, cb=250); e2 = (L[I.to(dev), torch.arange(600)] - own).abs().max().item()
    small = [c[:100] for c in C]; e3 = (L[:, :100] - Bo.cross(m, S, rows, small)).abs().max().item()
    print(f'{fam} today - model: paired {e1:.1e}, matrix {e2:.1e}, against board.cross {e3:.1e}  (log p about {own.mean():.1f})')
    assert max(e1, e2, e3) < 2e-3

    # 2. every head sums to 1 and the two orders of a relation sum to 1, at every dial value
    worst = [0., 0.]
    for name, kw in X.SETTINGS.items():
        T = rd.set(**kw).state(S, rows[:8]); worst[0] = max(worst[0], *(ones(T[h]) for h in 'nmt'))
        e = (T['base'][..., None] + T['pot'][..., preds[:, 0].clamp(min=0)]).transpose(1, 2)
        r = rd.role(e, rd.centre(preds)[:, None, None]).double().exp()
        worst[1] = max(worst[1], (r + r.transpose(-1, -2) - 1).abs().max().item())
        assert torch.isfinite(T['t']).all() and torch.isfinite(X.loglik(rd, T, cap, preds, I.to(dev) % 8)).all(), name
    print(f'{fam} largest |sum - 1|: word and predicate heads {worst[0]:.1e}, role {worst[1]:.1e}'); assert max(worst) < 1e-4

    # 3. tau = 1 equals the linear formulas, written out in double precision
    T = rd.set(tau=1.).state(S, rows[:8]); phi = m.image_state(S, rows[:8], dev)['phi'].double(); one = {}; err = {}
    for h in 'nmt':
        E, p0 = rd.E[h].double(), rd.lp0[h].double().exp(); a = p0 * getattr(m, f'b_{h}').double().exp(); d = m.d
        quad = a * (.05 + .95 * d * (phi @ E.t()).pow(2))
        Sm = .05 * a.sum() * torch.eye(d, device=dev).double() + .95 * d * E.t() @ (a[:, None] * E)
        top = torch.linalg.eigvalsh(Sm.cpu())[-1].item(); z = torch.einsum('imd,de,ime->im', phi, Sm, phi) / top; assert z.max() <= 1 + 1e-9
        one[h] = quad / top + (1 - z)[..., None] * p0                                                # p_1(w | site)
        print(f'{fam} head {h}: success on valid sites {z[T["valid"]].mean():.3f}')
    for h in 'nm': err[h] = (T[h][:, 1:].double().exp() - one[h][:, 1:]).abs().max().item()
    err['pair'] = (T['t'].double().exp() - .5 * (one['t'][:, :, None] + one['t'][:, None])).abs().max().item()
    e = (T['base'][..., None] + (T['pot'][..., preds.clamp(min=0)] * (preds >= 0)).sum(-1)).transpose(1, 2); c = rd.centre(preds)
    ps = torch.sigmoid(e.double() + c.double()[:, None]); linear = .5 + .5 * (ps[..., :, None] - ps[..., None, :])
    err['role'] = (rd.role(e, c[:, None, None]).double().exp() - linear).abs().max().item()
    print(f'{fam} tau 1 - linear formulas:', {k: f'{v:.1e}' for k, v in err.items()}); assert max(err.values()) < 1e-5

    # 4. the role centre is minus the mean potential over the held-out object sites
    full = m.eta(st['chi'], preds[None].expand(400, -1, -1))[:, :, 2:].permute(0, 2, 1)[st['valid'][:, 2:]].mean(0)
    print(f'{fam} centre + mean potential {(full + c).abs().max():.1e}'); assert (full + c).abs().max() < 1e-3
    return rd.set()


V = Bo.vocab(pickle.load(open(G.ST, 'rb'))); val = torch.load(X.OUT + 'val.pt', weights_only=False)
rd = {fam: check(fam, val, V) for fam in ('g2', 'gd')}
# 5. swapping nothing changes nothing; the averaged tables are normalised
with torch.no_grad():
    rows = torch.arange(8)
    for fam in rd:
        a, b = X.Swap(rd, fam, fam).state(val, rows), rd[fam].state(val[fam], rows); assert all(torch.equal(a[k], b[k]) for k in b)
    T = X.Swap(rd, 'avg', 'avg').state(val, rows)
    s = max((T[h].double().exp().sum(-1) - 1).abs().max().item() for h in ('n', 'm', 't', 'logpi'))
    print(f'averaged tables |sum - 1| {s:.1e}'); assert s < 1e-4
    # 6. bootstrap: the point estimate is the mean of the term means; no interval for a constant
    p, lo, hi = X.boot([[(torch.ones(50), torch.arange(50) // 3), (torch.zeros(20), torch.arange(20))]])
    assert abs(p - .5) + abs(lo - .5) + abs(hi - .5) < 1e-9
print('TEST DIALS OK')
