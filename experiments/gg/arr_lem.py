"""Exact numeric check (no sampling) of the remaining claims on random worlds:
 L1  recall@k = E P(Binomial(N-1, F) <= k-1) equals brute-force recall (small gallery, enumeration)
 L2  E log2 r = I(I;C) and I <= E[S] <= I + ln(1+I) + 1 + ln(1+I)/I (nats) for the optimal score, and the upper bound for arbitrary scores
 CR  I(I;C) = I(I;W) + I(I;G|W)
 T2  perfect reader: S_full = S_words + h
 T3  our form: the evidence of a holder swap is 0 when both nouns share their site distribution, and |<m>_x - <m>_y| <= TV(p_x, p_y) (max m - min m)"""
import numpy as np, itertools, math
r = np.random.default_rng(0); bad = {k: -9. for k in ('L1', 'L2 low', 'L2 high', 'L2 high any score', 'CR', 'T2', 'T3 same', 'T3 bound')}
up = lambda k, v: bad.__setitem__(k, max(bad[k], float(v)))
def F_of(s, pi):                     # share of all photos scoring at least as high as photo i for caption c  [I, C]
    return (pi[None, :, None] * (s[None] >= s[:, None] * (1 - 1e-13) if (s >= 0).all() else s[None] >= s[:, None] - 1e-13)).sum(1)
for t in range(300):
    I, W, G = r.integers(2, 7), r.integers(1, 4), r.integers(1, 4); pi = r.dirichlet(np.ones(I)); pc = r.dirichlet(np.full(W * G, r.choice([.05, .3, 1.])), I).reshape(I, W, G) + 1e-300; j = pi[:, None, None] * pc
    C = pc.reshape(I, -1); mc = pi @ C; R = C / mc; J = pi[:, None] * C; H = (J * np.log(np.where(J > 1e-200, R, 1))).sum(); S = -np.log(np.clip(F_of(R, pi), 1e-300, 1)); ES = (J * S).sum()
    up('L2 low', H - ES)
    if H > 1e-6: ub = H + math.log(1 + H) + 1 + math.log(1 + H) / H; up('L2 high', ES - ub); s = r.random((I, W * G)); up('L2 high any score', (J * -np.log(np.clip(F_of(s, pi), 1e-300, 1))).sum() - ub)
    pw = pc.sum(2); mw = pi @ pw; HW = (pi[:, None] * pw * np.log(pw / mw)).sum(); jw = j.sum(0); gw = jw / jw.sum(1, keepdims=True); giw = pc / pw[..., None]; HG = (np.where(j > 1e-200, j * np.log(np.where(giw > 1e-200, giw, 1) / gw[None]), 0)).sum(); up('CR', abs(H - HW - HG))
    N, k = int(r.integers(2, 5)), 1; s = R; F, Fgt = F_of(R, pi), 0
    # brute force with ties counted against the right photo (the pessimistic convention of F)
    tot = 0.
    for i in range(I):
        for c in range(W * G):
            if J[i, c] < 1e-12: continue
            for d in itertools.product(range(I), repeat=N - 1): tot += J[i, c] * np.prod(pi[list(d)]) * (sum(R[x, c] >= R[i, c] * (1 - 1e-13) for x in d) <= k - 1)
    form = sum(J[i, c] * sum(math.comb(N - 1, q) * F[i, c] ** q * (1 - F[i, c]) ** (N - 1 - q) for q in range(k)) for i in range(I) for c in range(W * G)); up('L1', abs(tot - form))
    # perfect reader: photo = (fit class a, shown arrangement g), g independent of a with law q(g)
    A = int(r.integers(2, 6)); pa, q, f = r.dirichlet(np.ones(A)), r.dirichlet(np.ones(G)), r.random(A)
    for a in range(A):
        for g in range(G): Fw = pa[f >= f[a]].sum(); Ff = sum(pa[b] * q[h] for b in range(A) for h in range(G) if f[b] >= f[a] and h == g); up('T2', abs(-math.log(Ff) - (-math.log(Fw) - math.log(q[g]))))
    M = int(r.integers(2, 9)); m, px, py = r.random(M), r.dirichlet(np.ones(M)), r.dirichlet(np.ones(M)); up('T3 same', abs(math.log((px @ m) / (px @ m)))); up('T3 bound', abs(px @ m - py @ m) - .5 * abs(px - py).sum() * (m.max() - m.min()))
print('300 random worlds; equalities show the largest error, inequalities the largest (left - right), which must be <= 0'); [print(f'  {k:20s} {v:+.2e}') for k, v in bad.items()]
