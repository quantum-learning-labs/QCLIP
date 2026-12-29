"""M2 round 1 (plan 2026-12-29_m2_lookalike_scenes_plan): captions = k x L grids of relations between look-alike nouns, scenes = M look-alike objects with two directed relation types.
score = M^-n sum over assignments of prod f.  Exact contraction (frontier, cost M^(k+1)), separate, trees, loopy message passing (Bethe), sequential Monte Carlo.
   m2_scenes.py test | need <M> <k,L;k,L;...> <mu,mu,...> <pairs> <tag> | sign <M> <k,L;...> <mu> <scenes> <tag>     -> out/m2/<tag>.json"""
import json, math, os, sys, time, torch, numpy as np
dev = 'cuda'; t0 = time.time(); tell = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); os.makedirs('out/m2', exist_ok=True)
def grid(k, L): node = lambda r, c: c * k + r; return [(node(r, c), node(r, c + 1), 0) for c in range(L - 1) for r in range(k)] + [(node(r, c), node(r + 1, c), 1) for c in range(L) for r in range(k - 1)]
def rewire(A, rng, sweeps=10):
    """double swaps of directed edges: every object keeps its out- and in-degree"""
    A = A.copy(); E = [tuple(e) for e in np.argwhere(A)]
    if len(E) < 2: return A
    for _ in range(sweeps * len(E)):
        i, j = rng.integers(len(E), size=2); (a, b), (c, d) = E[i], E[j]
        if i == j or a == d or c == b or A[a, d] or A[c, b]: continue
        A[a, b] = A[c, d] = False; A[a, d] = A[c, b] = True; E[i], E[j] = (a, d), (c, b)
    return A
def scenes(M, k, L, mu, N, seed, extra=1.):
    """-> relation factors [N, 2 scenes (true, wrong), 2 types, M, M] = likelihood ratio of 'related' against background, share of relations kept by the rewiring"""
    rng = np.random.default_rng(seed); E = grid(k, L); n = k * L; assert n <= M; A = np.zeros((N, 2, 2, M, M), bool)
    for i in range(N):
        q = rng.permutation(M)[:n]; a = (rng.random((2, M, M)) < extra / (M - 1)) & ~np.eye(M, dtype=bool)[None]
        for x, y, t in E: a[t, q[x], q[y]] = True
        A[i, 0] = a; A[i, 1] = np.stack([rewire(a[t], rng) for t in (0, 1)])
    kept = (A[:, 0] & A[:, 1]).sum() / A[:, 0].sum(); p = torch.tensor(A.mean((0, 1, 3, 4)) * M / (M - 1), device=dev).float()[None, None, :, None, None]; x = torch.tensor(A, device=dev).float() * 2 * mu - mu; g = torch.Generator(device=dev).manual_seed(seed); x = x + torch.randn(x.shape, device=dev, generator=g)
    return torch.exp(mu * x) / (p * torch.exp(mu * x) + (1 - p) * torch.exp(-mu * x)), float(kept)
def exact(F, k, L):
    """F [B, 2, M, M] -> log |Z|, sign (or phase); frontier of k nouns"""
    B, _, M, _ = F.shape; T = torch.full((B, M ** k), 1., device=dev, dtype=F.dtype); lg = torch.zeros(B, device=dev, dtype=torch.float64); H = F[:, 0] / M; V = F[:, 1]; one = torch.full_like(H, 1. / M)
    for c in range(L):
        for r in range(k):
            T = T.view(B, M ** r, M, M ** (k - r - 1)); T = torch.einsum('bpaq,bax->bpxq', T, H if c else one)
            if r: T = T.reshape(B, M ** (r - 1), M, M, M ** (k - r - 1)) * V[:, None, :, :, None]
            T = T.reshape(B, -1); s = T.abs().amax(1).clamp(min=1e-37); T = T / s[:, None]; lg += s.double().log()
    z = T.mean(1, dtype=torch.complex128 if T.is_complex() else torch.float64); return lg + z.abs().log(), z / z.abs()
def bethe(F, E, n, iters=150, damp=.5):
    """message passing on the edge list E: exact on trees; log Z of Bethe"""
    B, _, M, _ = F.shape; W = torch.stack([F[:, t] for _, _, t in E], 1); a = torch.tensor([e[0] for e in E], device=dev); b = torch.tensor([e[1] for e in E], device=dev); m = len(E); to = torch.cat([b, a]); fr = torch.cat([a, b]); rev = torch.cat([torch.arange(m, 2 * m), torch.arange(m)]).to(dev); W2 = torch.cat([W, W.transpose(2, 3)], 1); l = torch.zeros(B, 2 * m, M, device=dev)      # l[e]: log message along directed edge e, about its target
    inc = lambda l: torch.zeros(B, n, M, device=dev).index_add_(1, to, l)
    for i in range(iters):
        cav = inc(l)[:, fr] - l[:, rev]; q = torch.softmax(cav, -1); new = torch.einsum('bex,bexy->bey', q, W2).clamp(min=1e-37).log(); new = new - torch.logsumexp(new, -1, keepdim=True); l = new if damp == 0 else (1 - damp) * new + damp * l
    s = inc(l); deg = torch.bincount(to, minlength=n).float(); zv = torch.logsumexp(s, -1) - math.log(M); cav = s[:, fr] - l[:, rev]; ze = torch.logsumexp((cav[:, :m, :, None] + cav[:, m:, None, :] + W.log()).flatten(2), -1) - 2 * math.log(M); return ((1 - deg) * zv).sum(1) + ze.sum(1)
def smc(F, k, L, P, seed=0, chunk=2 ** 24):
    """sequential Monte Carlo along the same order, proposal = both known relations of the new noun, resampling at every noun.  Signed or complex factors: |f| drives the walk, the phase is carried"""
    B, _, M, _ = F.shape; out, sg = [], []; g = torch.Generator(device=dev).manual_seed(seed)
    for G in F.split(max(1, chunk // (P * M))):
        b = len(G); ab, ph = G.abs(), G / G.abs().clamp(min=1e-30); ix = torch.arange(b, device=dev)[:, None]; X = torch.zeros(b, P, k, dtype=torch.long, device=dev); S = torch.ones(b, P, dtype=G.dtype, device=dev); lg = torch.zeros(b, dtype=torch.float64, device=dev)
        for c in range(L):
            for r in range(k):
                w = torch.ones(b, P, M, device=dev) / M
                if c: w = w * ab[ix, 0, X[..., r]]
                if r: w = w * ab[ix, 1, X[..., r - 1]]
                C = w.cumsum(-1); W = C[..., -1]; x = (C < torch.rand(b, P, 1, device=dev, generator=g) * W[..., None]).sum(-1).clamp(max=M - 1); s = S
                if c: s = s * ph[ix, 0, X[..., r], x]
                if r: s = s * ph[ix, 1, X[..., r - 1], x]
                X = X.clone(); X[..., r] = x; mw = W.mean(1, dtype=torch.float64); lg += mw.log(); cw = (W.double() / mw[:, None] / P).cumsum(1); u = (torch.arange(P, device=dev)[None] + torch.rand(b, 1, device=dev, generator=g, dtype=torch.float64)) / P; a = torch.searchsorted(cw, u).clamp(max=P - 1); X = X.gather(1, a[..., None].expand(-1, -1, k)); S = s.gather(1, a)
        z = S.mean(1); out.append(lg + z.abs().double().clamp(min=1e-300).log()); sg.append(z / z.abs().clamp(min=1e-30))
    return torch.cat(out), torch.cat(sg)
def comb(k, L): E = grid(k, L); return [[e for e in E if e[2] == 0 or e[0] < k], [e for e in E if e[2] == 1 or e[0] % k == 0]]
def run(F, fn, bs): return torch.cat([fn(F[i:i + bs]) for i in range(0, len(F), bs)])
def bsize(M, k): return max(1, int(6e8 // M ** (k + 0)) // 8) if k > 3 else 256
def need(M, shapes, mus, N, tag, Ps=(100, 1000, 10000)):
    R = []; wins = lambda s: ((s[:, 0] > s[:, 1] + 1e-9).double() + .5 * ((s[:, 0] - s[:, 1]).abs() <= 1e-9).double())
    for k, L in shapes:
        for mu in mus:
            F, kept = scenes(M, k, L, mu, N, 1000 * k + int(100 * mu)); Q = F.flatten(0, 1); n = k * L; E = grid(k, L); S = {}; T = {}
            def do(name, fn, bs=256): torch.cuda.synchronize(); t = time.time(); S[name] = run(Q, fn, bs).double().view(N, 2); torch.cuda.synchronize(); T[name] = (time.time() - t) / (2 * N)
            big = M ** k > 2e7; big or do('exact', lambda f: exact(f, k, L)[0], bsize(M, k)); do('separate', lambda f: sum(f[:, t].mean((1, 2)).log() for _, _, t in E))
            if k > 1:
                for j, e in enumerate(comb(k, L)): do(f'tree {j}', lambda f: bethe(f, e, n, 2 * (k + L), 0.))
                S['two trees'] = S['tree 0'] + S['tree 1']
            do('message passing', lambda f: bethe(f, E, n))
            for P in Ps: do(f'sampling {P}', lambda f: smc(f, k, L, P)[0])
            if big: S['exact'] = S[f'sampling {Ps[-1]}']      # too large for the exact sum: the largest sampler is the reference
            ex = wins(S['exact']); row = dict(M=M, k=k, L=L, mu=mu, N=N, kept=kept, acc={}, time=T)
            for q, s in S.items(): v = wins(s); d = ex - v; row['acc'][q] = (v.mean().item(), d.mean().item(), 1.96 * d.std().item() / N ** .5, (s - S['exact']).abs().median().item())
            R.append(row); json.dump(R, open(f'out/m2/{tag}.json', 'w'), indent=1); tell(f'M {M} grid {k}x{L} mu {mu} kept {kept:.2f} |', ('REFERENCE = largest sampler ' if big else ''), ' '.join(f'{q} {v[0]:.3f}' + (f'({v[1]:+.3f}+-{v[2]:.3f})' if q != 'exact' else '') for q, v in row['acc'].items()))
def sign(M, shapes, mu, N, tag):
    R = []
    for k, L in shapes:
        F = scenes(M, k, L, mu, N, 77 + k)[0][:, 0]; g = torch.Generator(device=dev).manual_seed(5); u = torch.rand(F.shape, device=dev, generator=g); a = 2 * math.pi * torch.rand(F.shape, device=dev, generator=g)
        for name, G in {'nonnegative': F, **{f'signs, share {q}': F * (1 - 2 * (u < q).float()) for q in (.02, .05, .1, .25, .5)}, 'phases': torch.polar(F, a)}.items():
            lz, sz = zip(*[exact(G[i:i + bsize(M, k)], k, L) for i in range(0, N, bsize(M, k))]); lz, sz = torch.cat(lz), torch.cat(sz); lp = run(F, lambda f: exact(f, k, L)[0], bsize(M, k)); row = dict(M=M, k=k, L=L, kind=name, size=(lz - lp).median().item(), err={})
            for P in (100, 1000, 10000, 100000): l, s = smc(G, k, L, P, 3); row['err'][P] = (((l - lz).exp() * s - sz).abs()).median().item()
            R.append(row); json.dump(R, open(f'out/m2/{tag}.json', 'w'), indent=1); tell(f'M {M} grid {k}x{L} {name:18s} log |Z| / Z(all positive) {row["size"]:7.2f} | median relative error', {P: '%.3g' % e for P, e in row['err'].items()})
def test():
    F, kept = scenes(6, 2, 3, .8, 8, 0); Q = F[:, 0].double().float(); import itertools; E = grid(2, 3); z = []
    for f in Q[:3].cpu().double(): z.append(math.log(sum(math.prod(f[t, a[x], a[y]].item() for x, y, t in E) for a in itertools.product(range(6), repeat=6)) / 6 ** 6))
    e = exact(Q, 2, 3)[0]; tell('exact against enumeration', [round(e[i].item() - z[i], 7) for i in range(3)]); assert max(abs(e[i].item() - z[i]) for i in range(3)) < 1e-4
    t = comb(2, 3)[0]; z = [math.log(sum(math.prod(f[q, a[x], a[y]].item() for x, y, q in t) for a in itertools.product(range(6), repeat=6)) / 6 ** 6) for f in Q[:2].cpu().double()]; b = bethe(Q[:2], t, 6, 12, 0.); tell('tree against enumeration', [round(b[i].item() - z[i], 6) for i in range(2)]); assert max(abs(b[i].item() - z[i]) for i in range(2)) < 1e-3
    tell('path: message passing - exact', (bethe(Q, grid(1, 6), 6, 14, 0.) - exact(Q, 1, 6)[0]).abs().max().item()); s = torch.stack([smc(Q, 2, 3, 100000, i)[0] for i in range(4)]); tell('sampling 100000 - exact, largest', (s - e).abs().max().item())
    a = F[:, 0].log(); G = Q * (1 - 2 * (torch.rand(Q.shape, device=dev) < .1).float()); l, sg = exact(G, 2, 3); f = G[0].cpu().double(); z = sum(math.prod(f[t, a[x], a[y]].item() for x, y, t in E) for a in itertools.product(range(6), repeat=6)) / 6 ** 6; tell('signed: exact', (l[0].exp() * sg[0]).item(), 'enumeration', z); assert abs((l[0].exp() * sg[0]).item() - z) < 1e-4 * abs(z) + 1e-6; q = [smc(G, 2, 3, 100000, i) for i in range(3)]; tell('signed sampling, first scene', [(x[0].exp() * y[0]).item() for x, y in q])
    A = F; rng = np.random.default_rng(0); a = rng.random((9, 9)) < .3; np.fill_diagonal(a, False); r = rewire(a, rng); assert (a.sum(0) == r.sum(0)).all() and (a.sum(1) == r.sum(1)).all() and not r.diagonal().any(); tell('rewiring keeps degrees; relations kept', kept); print('TEST OK')
sh = lambda s: [tuple(map(int, x.split(','))) for x in s.split(';')]
torch.set_grad_enabled(False); a = sys.argv
if a[1] == 'test': test()
if a[1] == 'need': need(int(a[2]), sh(a[3]), [float(x) for x in a[4].split(',')], int(a[5]), a[6], *([tuple(int(x) for x in a[7].split(','))] if len(a) > 7 else []))
if a[1] == 'sign': sign(int(a[2]), sh(a[3]), float(a[4]), int(a[5]), a[6])
print('M2 DONE')
