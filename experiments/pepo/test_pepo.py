"""Unit tests for pepo.py (spec v3; v2 sec. 12 + verify_specv2 fixes: U3 mild case, U8b, U10, U11b, U13, U16).  CPU, float64, tiny grids, brute force over all bond configurations.
Run: DEV=cpu COMB_SRC=<dir with joint.py, weak.py> python test_pepo.py      (prints one PASS/FAIL line per test, exit 1 on any failure)"""
import os, sys, math, random, itertools, time, traceback, ast
os.environ.setdefault('DEV', 'cpu'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn.functional as F
torch.set_default_dtype(torch.float64); torch.manual_seed(0)
import pepo as P

def rand_sites(B, g, d, D, chi=1, filt=False, gen=None):
    """random positive raw site tensors -> folded composite T, O (arm T trace or arm F filter)"""
    A = torch.rand(B, g * g, d, d, D, D, D, D, generator=gen) ** 2 + .05
    if not filt: T = A.diagonal(dim1=2, dim2=3).sum(-1); O = A.flatten(2, 3)
    else:
        vin = torch.rand(d, generator=gen) + .1; Fo = torch.rand(g * g, chi, chi, d, generator=gen) + .1
        T = torch.einsum('i,bpiohkud,pxyo->bphxkyud', vin, A, Fo).reshape(B, g * g, D * chi, D * chi, D, D)
        O = torch.einsum('bpahkud,xy->bpahxkyud', A.flatten(2, 3), torch.eye(chi)).reshape(B, g * g, d * d, D * chi, D * chi, D, D)
    T, O = P.fold(T, O, g, chi); return A, T, O

def brute_tables(T, O, g):
    """one photo: T [P,Dh,Dh,Dv,Dv], O [P,n,...] folded -> per-config site values tv [P,N], ov [P,n,N]; raster chain of horizontal bonds
    (row ends included: folding leaves only the filter part there), vertical bonds p -- p+g; boundary legs at index 0"""
    Pn = g * g; Dh, Dv = T.shape[1], T.shape[3]
    ch = torch.tensor(list(itertools.product(range(Dh), repeat=Pn - 1))); vv = torch.tensor(list(itertools.product(range(Dv), repeat=Pn - g)))
    H = ch.repeat_interleave(len(vv), 0); V = vv.repeat(len(ch), 1); zero = torch.zeros(len(H), dtype=torch.long); tv, ov = [], []
    for p in range(Pn):
        l = H[:, p - 1] if p > 0 else zero; r = H[:, p] if p < Pn - 1 else zero; u = V[:, p - g] if p >= g else zero; dn = V[:, p] if p < Pn - g else zero
        tv.append(T[p][l, r, u, dn]); ov.append(O[p][:, l, r, u, dn])
    return torch.stack(tv), torch.stack(ov)

def brute_K(T, O, g):
    tv, ov = brute_tables(T, O, g); Pn = g * g; Z = tv.prod(0).sum(); pi, pj = P.pair_order(g); K = []
    for a, b in zip(pi.tolist(), pj.tolist()):
        rest = torch.ones_like(tv[0])
        for q in range(Pn):
            if q not in (a, b): rest = rest * tv[q]
        K.append(torch.einsum('n,an,bn->ab', rest, ov[a], ov[b]) / Z)
    K1 = []
    for a in range(Pn):
        rest = torch.ones_like(tv[0])
        for q in range(Pn):
            if q != a: rest = rest * tv[q]
        K1.append(torch.einsum('n,an->a', rest, ov[a]) / Z)
    return torch.stack(K), torch.stack(K1), Z

R = []
def test(name):
    def deco(f):
        t0 = time.time()
        try: msg = f(); R.append((name, True)); print(f'PASS {name} ({time.time() - t0:.1f}s) {msg or ""}', flush=True)
        except Exception as e: R.append((name, False)); print(f'FAIL {name}: {e!r}', flush=True); traceback.print_exc()
        return f
    return deco

gen = torch.Generator().manual_seed(1)

@test('U1 row-scheme K and K1 == brute force (arm T: g2/g3, D1/D2; arm F: g2 D2 chi2, g3 D1 chi2)')
def _():
    worst = 0.
    for g, d, D, chi, filt in [(2, 2, 1, 1, False), (2, 2, 2, 1, False), (3, 2, 1, 1, False), (3, 2, 2, 1, False), (3, 3, 2, 1, False),
                               (2, 2, 2, 2, True), (3, 2, 1, 2, True), (2, 2, 2, 1, True)]:
        _, T, O = rand_sites(2, g, d, D, chi, filt, gen); Kh, K1, logZ = P.two_point(T, O, g, chi, ckpt=False)
        for b in range(2):
            Kb, K1b, Zb = brute_K(T[b], O[b], g)
            e = max(((Kh[b] - Kb).abs() / Kb.abs().clamp_min(1e-300)).max().item(), ((K1[b] - K1b).abs() / K1b).max().item(), abs(logZ[b].item() - Zb.log().item()))
            worst = max(worst, e); assert e < 1e-10, (g, d, D, chi, filt, e)
    return f'max rel err {worst:.1e}'

@test('U1c checkpointed same-row blocks give the same K and gradients')
def _():
    _, T, O = rand_sites(2, 4, 2, 2, 1, False, gen); T.requires_grad_(); W = torch.rand(2, 4 * 4 * 15 // 2, 4, 4, generator=gen)
    k1 = P.two_point(T, O, 4, 1, ckpt=False)[0]; g1, = torch.autograd.grad((k1 * W).sum(), T)
    k2 = P.two_point(T, O, 4, 1, ckpt=True)[0]; g2, = torch.autograd.grad((k2 * W).sum(), T)
    assert (k1 - k2).abs().max() < 1e-14 and (g1 - g2).abs().max() < 1e-12

@test('U2 one-fact generating function (raster channels) == K-route pair sum (g3 arm T, g3 arm F chi2 D2, g4, g8 arm T d4)')
def _():
    worst = 0.
    for g, d, D, chi, filt in [(3, 2, 2, 1, False), (3, 2, 2, 2, True), (4, 3, 2, 1, False), (8, 4, 2, 1, False)]:
        B = 2; _, T, O = rand_sites(B, g, d, D, chi, filt, gen); Kh, _, _ = P.two_point(T, O, g, chi, ckpt=False)
        al, be, Rm = torch.rand(B, d, generator=gen), torch.rand(B, d, generator=gen), torch.rand(B, d, d, generator=gen)
        w1, w2 = torch.rand(B, g * g, generator=gen), torch.rand(B, g * g, generator=gen)
        gf = P.gf_raster(T, O, g, [dict(al=al, be=be, R=Rm, ws=w1, wo=w2)])
        u = P.make_u(al, be, Rm)                                                               # Q = B facts; compare fact b on photo b
        tot, sh, _ = P.pair_sum(Kh, w1.log()[None].expand(B, -1, -1), w2.log()[None].expand(B, -1, -1), u, g)
        ks = (tot * sh.exp()).diagonal(); e = ((gf - ks).abs() / ks).max().item(); worst = max(worst, e); assert e < 1e-10, (g, e)
    return f'max rel err {worst:.1e}'

@test('U2b pair_sum == dense double loop over ordered pairs; QCHUNK independence')
def _():
    g, d = 3, 2; _, T, O = rand_sites(2, g, d, 2, 1, False, gen); Kh, _, _ = P.two_point(T, O, g, 1, ckpt=False); Kd = P.dense_K(Kh, g)
    Q = 5; al, be, Rm = torch.rand(Q, d), torch.rand(Q, d), torch.rand(Q, d, d); W1, W2 = torch.rand(Q, 2, g * g), torch.rand(Q, 2, g * g); u = P.make_u(al, be, Rm)
    ref = torch.zeros(Q, 2)
    for q in range(Q):
        for b in range(2):
            for m in range(g * g):
                for n in range(g * g):
                    if m != n: ref[q, b] += W1[q, b, m] * W2[q, b, n] * (u[q] * Kd[b, m, n]).sum()
    t1, s1, _ = P.pair_sum(Kh, W1.log(), W2.log(), u, g, qchunk=2); t2, s2, _ = P.pair_sum(Kh, W1.log(), W2.log(), u, g, qchunk=64); t1, t2 = t1 * s1.exp(), t2 * s2.exp()
    assert ((t1 - ref).abs() / ref).max() < 1e-12 and ((t2 - ref).abs() / ref).max() < 1e-12

def tiny(arm, g=3, d=4, KG=8, **kw): torch.manual_seed(3); return P.PEPO(50, 40, arm, g=g, d=d, KG=KG, **kw).eval()   # eval: no dropout
def facts(Q, nn_=50, nt=40):
    n = torch.randint(0, nn_, (Q, 2)); p = torch.randint(-1, nt, (Q, 4)); p[:, 0] = p[:, 0].clamp(min=1); return n, p

@test('U3 closed form D=1 == general row scheme at D=1 (T1 and P1), float64 and float32; perturbation .3 (relative fp32 tol) and .05 (absolute)')
def _():
    out = []
    for arm, sc in (('T1', .3), ('P1', .3), ('T1', .05), ('P1', .05)):
        M = tiny(arm); z = P.cell_z(torch.randn(4, 9, 256), 3); n, p = facts(4)
        with torch.no_grad():
            for prm in M.parameters(): prm.add_(sc * torch.randn_like(prm))
        S1 = M.score(z, n, p)
        q1, q2, al, be, Rm, _ = M.text(n, p); (f1, f2), _, _ = M.unary(z, q1, q2); T, O, _, _ = M.sites(z); Kh, _, _ = P.two_point(T, O, 3, 1, ckpt=False)
        tot, sh, _ = P.pair_sum(Kh, f1, f2, P.make_u(al, be, Rm), 3)
        S2 = tot.log() + sh - math.log(72)
        assert (S1 - S2).abs().max() < 1e-10, (arm, (S1 - S2).abs().max())
        M32 = tiny(arm).float(); M32.load_state_dict({k: v.float() for k, v in M.state_dict().items()}); S3 = M32.score(z.float(), n, p)
        e32 = ((S3.double() - S1).abs() / S1.abs().clamp_min(1)).max().item(); a32 = (S3.double() - S1).abs().max().item()
        out.append(f'{arm}@{sc} |S| <= {S1.abs().max():.1f}, fp32 rel {e32:.1e} abs {a32:.1e}'); assert e32 < 1e-5, (arm, e32)
        if sc < .1: assert a32 < 1e-4, (arm, sc, a32)
    return '; '.join(out)

@test('U3b sharp pointers on one cell (diagonal dominates by 30 nats): fp32 off-diagonal sums == fp64 brute force (v1 closed form cancelled)')
def _():
    Pn = 9; f1 = torch.randn(3, 2, Pn); f2 = torch.randn(3, 2, Pn); f1[..., 4] += 30; f2[..., 4] += 30; off = ~torch.eye(Pn, dtype=torch.bool)
    ref = torch.logsumexp((f1[..., :, None] + f2[..., None, :])[..., off], -1)
    got = torch.logsumexp(P.excl_lse(f2.float(), -1) + f1.float(), -1).double(); e1 = (got - ref).abs().max().item()
    old = (f1.float().exp().sum(-1) * f2.float().exp().sum(-1) - (f1.float().exp() * f2.float().exp()).sum(-1)).clamp_min(1e-30).log().double(); e0 = (old - ref).abs().max().item()
    _, T, O = rand_sites(2, 3, 2, 2, 1, False, gen); Kh, _, _ = P.two_point(T, O, 3, 1, ckpt=False); u = P.make_u(torch.rand(3, 2), torch.rand(3, 2), torch.rand(3, 2, 2))
    t64, s64, _ = P.pair_sum(Kh, f1, f2, u, 3); t32, s32, _ = P.pair_sum(Kh.float(), f1.float(), f2.float(), u.float(), 3)
    e2 = ((t32.log() + s32).double() - (t64.log() + s64)).abs().max().item(); assert e1 < 1e-5 and e2 < 1e-5, (e1, e2)
    return f'fp32 err: exclusive lse {e1:.1e}, pair_sum {e2:.1e}; v1 closed form {e0:.1e}'

@test('U4 K invariant to per-site rescaling of A (arm T and arm F)')
def _():
    for chi, filt in ((1, False), (2, True)):
        A, T, O = rand_sites(2, 3, 2, 2, chi, filt, gen); lam = torch.rand(2, 9, generator=gen) * 10 + .01
        Kh, K1, _ = P.two_point(T, O, 3, chi, ckpt=False)
        Kh2, K12, _ = P.two_point(T * lam[:, :, None, None, None, None], O * lam[:, :, None, None, None, None, None], 3, chi, ckpt=False)
        assert ((Kh - Kh2).abs() / Kh).max() < 1e-12 and ((K1 - K12).abs() / K1).max() < 1e-12

@test('U4b gradcheck of two_point through folding (g2, D2, d2; detached normalisers are exact)')
def _():
    A = (torch.rand(1, 4, 2, 2, 2, 2, 2, 2, generator=gen) + .1).requires_grad_(); W = torch.rand(1, 6, 4, 4, generator=gen); W1 = torch.rand(1, 4, 4, generator=gen)
    def f(A):
        An = A / A.sum((2, 3, 4, 5, 6, 7), keepdim=True).detach(); T, O = P.fold(An.diagonal(dim1=2, dim2=3).sum(-1), An.flatten(2, 3), 2, 1)
        Kh, K1, _ = P.two_point(T, O, 2, 1, ckpt=False); return (Kh * W).sum() + (K1 * W1).sum()
    assert torch.autograd.gradcheck(f, (A,), eps=1e-6, atol=1e-8)

@test('U4c gradcheck of the full T2 score w.r.t. generators (g2, d2, KG4)')
def _():
    M = tiny('T2', g=2, d=2, KG=4); z = P.cell_z(torch.randn(2, 4, 256), 2); n, p = facts(2)
    with torch.no_grad(): M.Wa.weight.normal_(); M.Wr.weight.normal_()
    Om = M.Om.detach().clone().requires_grad_()
    def fs(Om):
        old = M.Om; del M.Om; M.Om = Om; out = M.score(z, n, p).sum(); del M.Om; M.Om = old; return out
    assert torch.autograd.gradcheck(fs, (Om,), eps=1e-6, atol=1e-7)

@test('U5 (GPU only, skipped here): fp32 GPU vs float64 CPU and TF32 effect')
def _():
    if not torch.cuda.is_available(): return 'skipped: no GPU in this job'
    M = tiny('T2', g=8); z = P.cell_z(torch.randn(4, 64, 256), 8); n, p = facts(4); S64 = M.score(z, n, p)
    Mg = tiny('T2', g=8).float().cuda(); Mg.load_state_dict({k: v.float() for k, v in M.state_dict().items()}); S32 = Mg.score(z.float().cuda(), n.cuda(), p.cuda()).double().cpu()
    assert (S32 - S64).abs().max() < 1e-4

@test('U6 plumbing parity: PEPO with C=1 == Joint C on cells without diagonal; JC/JCC == weak.score on cells; JCn == double loop')
def _():
    if not os.path.exists(os.path.join(P.COMB_SRC, 'joint.py')): return 'skipped: COMB_SRC has no joint.py'
    P.take('joint.py', 'Joint'); src = open(os.path.join(P.COMB_SRC, 'weak.py')).read(); node = [x for x in ast.parse(src).body if getattr(x, 'name', '') == 'score'][0]
    ns = dict(torch=torch, F=F); exec(ast.get_source_segment(src, node), ns); wscore = ns['score']
    g = 3; Pn = 9; x = torch.randn(4, Pn, 256); z = P.cell_z(x, g); b = P.cell_boxes(g)[None].expand(4, -1, -1); v = torch.ones(4, Pn, dtype=torch.bool); n, p = facts(4)
    for jarm in ('C', 'J'):
        torch.manual_seed(5); Mj = P.JCells(50, 40, 'JC' + ('C' if jarm == 'C' else ''), g).eval()
        with torch.no_grad():
            for prm in Mj.parameters(): prm.add_(.2 * torch.randn_like(prm))
        s1 = Mj.score(z, n, p); s2 = wscore(Mj.M, x, b, v, n[:, None], p[:, None], False)
        assert (s1 - s2).abs().max() < 1e-6, (jarm, (s1 - s2).abs().max())   # weak.score takes log(#regions) in fp32 (v.sum(1).float().log()): 1e-7 level
        Mn = P.JCells(50, 40, 'JC' + ('C' if jarm == 'C' else '') + 'n', g).eval(); Mn.load_state_dict(Mj.state_dict()); s3 = Mn.score(z, n, p)
        # double loop reference for the no-diagonal arm
        h, gg = Mj.M.h(z), Mj.M.g(z)[..., 0]; mm = (p > 0).double()[..., None]; t = torch.cat([Mj.M.Ec(n[:, 0]), (Mj.M.Pc(p.clamp(min=0)) * mm).sum(1) / mm.sum(1).clamp(min=1), Mj.M.Ec(n[:, 1])], -1)
        e1, e2 = Mj.M.q(t).chunk(2, -1); f1 = torch.einsum('bmd,qd->qbm', h, Mj.M.E(n[:, 0]) + e1) + gg; f2 = torch.einsum('bmd,qd->qbm', h, Mj.M.E(n[:, 1]) + e2) + gg
        S = f1[..., None] + f2[:, :, None]
        if jarm == 'J': r1, r2 = Mj.M.r(t).chunk(2, -1); S = S + torch.einsum('mnk,qk->qmn', Mj.M.pg(Mj.geo), r1)[:, None] + torch.einsum('bmk,qk,bnk->qbmn', Mj.M.a(z), r2, Mj.M.b(z))
        ref = torch.logsumexp(S.flatten(2)[..., ~torch.eye(Pn, dtype=torch.bool).flatten()], -1) - math.log(Pn * (Pn - 1))
        assert (s3 - ref).abs().max() < 1e-9, ('nodiag', jarm, (s3 - ref).abs().max().item())
    torch.manual_seed(6); Mc = P.JCells(50, 40, 'JCCn', g).eval(); Mp = tiny('P2', g=g).eval()
    with torch.no_grad():
        for prm in Mc.parameters(): prm.add_(.2 * torch.randn_like(prm))
    sd = {k[2:]: v for k, v in Mc.state_dict().items() if k.startswith('M.')}; missing = Mp.load_state_dict(sd, strict=False)
    Mp.force_C1 = True; s4 = Mp.score(z, n, p); s5 = Mc.score(z, n, p); assert (s4 - s5).abs().max() < 1e-9, ('C1', (s4 - s5).abs().max().item(), missing)

@test('U7 MI: 0 at D=1 (fp64, < 1e-12), symmetric, equal to MI of the brute-force K; > 0 at D=2')
def _():
    _, T, O = rand_sites(1, 3, 2, 1, 1, False, gen); Kh, _, _ = P.two_point(T, O, 3, 1, ckpt=False); assert P.insertion_mi(Kh).abs().max() < 1e-12
    _, T, O = rand_sites(1, 3, 2, 2, 1, False, gen); Kh, _, _ = P.two_point(T, O, 3, 1, ckpt=False); mi = P.insertion_mi(Kh)
    assert (mi - P.insertion_mi(Kh.transpose(-1, -2))).abs().max() < 1e-14
    Kb, _, _ = brute_K(T[0], O[0], 3); assert (P.insertion_mi(Kb) - mi[0]).abs().max() < 1e-12 and mi.min() > 0
    return f'D=2 mean MI {mi.mean():.2e}'

@test('U8 rng parity with comb2 (main stream untouched by negatives; same sample/choice sequence)')
def _():
    N, ntr, g = 60, 50, 3; V = torch.ones(N, 36, dtype=torch.bool); tc = torch.cat([torch.randint(0, 50, (200, 2)), torch.randint(1, 40, (200, 4))], 1)
    fc = [random.Random(i).sample(range(200), 3) for i in range(N)]; cidx = torch.arange(N); XC = torch.randn(N, 9, 256)
    tasks = [P.Task(fc, tc, 'cap', V, cidx, ntr), P.Task(fc, tc, 'mix', V, cidx, ntr)]
    ref = random.Random(7)
    for k in range(2):
        for t in tasks: ix = ref.sample(t.tri, 8); [ref.choice(t.f[i]) for i in ix]
    for arm in ('T2', 'T2X', 'T2N'):
        M = tiny(arm); rng, rng2 = random.Random(7), random.Random(1007)
        for k in range(2):
            for t in tasks: t.loss(M, rng.sample(t.tri, 8), rng, XC, rng2)
        assert rng.getstate() == ref.getstate(), arm

@test('U8b rng and photo-set parity against comb2.py\'s own Task class (exec from COMB_SRC, stub score)')
def _():
    src = os.path.join(P.COMB_SRC, 'comb2.py')
    if not os.path.exists(src): return 'skipped: COMB_SRC has no comb2.py'
    s_ = open(src).read(); node = [x for x in ast.parse(s_).body if getattr(x, 'name', '') == 'Task'][0]
    N, ntr, g = 60, 50, 3; gV = torch.Generator().manual_seed(4); V = torch.rand(N, 36, generator=gV) > .8
    tc = torch.cat([torch.randint(0, 50, (200, 2)), torch.randint(1, 40, (200, 4))], 1); fc = [random.Random(i).sample(range(200), 3) if i % 7 else [] for i in range(N)]
    stub = lambda M, x, b, v, n_, p_, sh: torch.zeros(len(x), len(x))
    ns = dict(torch=torch, F=F, SL=P.SL, V=V, n=ntr, N=N, SP={}, dev='cpu', X=torch.zeros(N, 36, 256), B=torch.zeros(N, 36, 4), score=stub)
    exec(ast.get_source_segment(s_, node), ns); C2 = ns['Task']
    ref_tasks = [C2(fc, tc, 'cap'), C2(fc, tc, 'mix')]; cidx = torch.arange(N); XC = torch.randn(N, 9, 256)
    tasks = [P.Task(fc, tc, 'cap', V, cidx, ntr), P.Task(fc, tc, 'mix', V, cidx, ntr)]
    for t, r in zip(tasks, ref_tasks): assert t.tri == r.tri and t.hel == r.hel, 'photo sets differ from comb2'
    ref = random.Random(7)
    for k in range(2):
        for r in ref_tasks: r.loss(None, ref.sample(r.tri, 8), ref)
    for arm in ('T2', 'T2X', 'T2N', 'JC'):
        if arm == 'JC' and not os.path.exists(os.path.join(P.COMB_SRC, 'joint.py')): continue
        torch.manual_seed(0); M = P.build(arm, 50, 40, g) if arm.startswith('JC') else tiny(arm); rng, rng2 = random.Random(7), random.Random(1007)
        for k in range(2):
            for t in tasks: t.loss(M, rng.sample(t.tri, 8), rng, XC, rng2)
        assert rng.getstate() == ref.getstate(), arm
    return f'photo sets {[len(t.tri) for t in tasks]} / held {[len(t.hel) for t in tasks]} equal comb2; rng state equal after 2 steps (T2, T2X, T2N, JC)'

@test('U9 product projection: exact at D=1; differs at D=2; prodK score finite')
def _():
    _, T, O = rand_sites(2, 3, 2, 1, 1, False, gen); Kh, K1, _ = P.two_point(T, O, 3, 1, ckpt=False); assert ((P.product_K(K1, 3) - Kh).abs() / Kh).max() < 1e-12
    _, T, O = rand_sites(2, 3, 2, 2, 1, False, gen); Kh, K1, _ = P.two_point(T, O, 3, 1, ckpt=False); assert ((P.product_K(K1, 3) - Kh).abs() / Kh).max() > 1e-4
    M = tiny('T2'); z = P.cell_z(torch.randn(3, 9, 256), 3); n, p = facts(3); M.prodK = True; assert torch.isfinite(M.score(z, n, p)).all()

def item_facts(I):
    n = torch.randint(0, 50, (I, 4, 2)); n[:, :, 0] = n[:, :1, 0]; p = torch.randint(1, 40, (I, 4, 4)); return n, p

@test('U10 readouts (mild perturbation .05, non-uniform alpha): D_G == 0 at D=1 / prodK / T1g; D_G != 0 at D=2 and L_G not top-term saturated; Gamma(m,m) = 1; per-fact constants cancel')
def _():
    I = 3; z = P.cell_z(torch.randn(I, 9, 256), 3); n, p = item_facts(I); out = []
    for arm, prod in (('T1', False), ('T2', True), ('P1', False), ('T1g', False), ('T2', False), ('P2', False)):
        torch.manual_seed(3); M = tiny(arm).eval(); M.prodK = prod
        with torch.no_grad():
            for prm in M.parameters(): prm.add_(.05 * torch.randn_like(prm))
            if arm.startswith('T'): M.Wa.weight.normal_(0, 1.)                                 # alpha must weight the label-carrying physical values
        st = P.photo_state(M, z); S, base, v = P.fact_sites(M, st, n, p); LG, top = {}, []
        for a, c in itertools.combinations(range(4), 2):
            lg = P.log_gamma_pepo(st, v, a, c); LG[a, c] = P.L_G(S, base, a, c, lg)
            t = (S[:, a] - base[:, a] / 2)[:, :, None] + (S[:, c] - base[:, c] / 2)[:, None, :] + lg; top.append((t.flatten(1).amax(-1) - t.flatten(1).logsumexp(-1)).exp())
        Dg = P.D_stat(LG).abs().max().item(); sh = torch.stack(top).mean().item(); out.append(f'{arm}{"-prodK" if prod else ""} |D_G| {Dg:.1e} (top share {sh:.2f})')
        assert torch.isfinite(S).all(), arm
        if M.D == 1 or prod: assert Dg < 1e-9, (arm, prod, Dg)
        else: assert Dg > 1e-7 and sh < .9, (arm, Dg, sh)                                     # can fail: the lattice must reach the readout
        lg = P.log_gamma_pepo(st, v, 0, 1); assert lg.diagonal(0, 1, 2).abs().max() == 0
        L = {(a, c): P.L_default(S, base, a, c) for a, c in itertools.combinations(range(4), 2)}; D0 = P.D_stat(L)
        cst = torch.randn(4); S2 = S + cst[None, :, None]; L2 = {(a, c): P.L_default(S2, base, a, c) for a, c in itertools.combinations(range(4), 2)}
        LG2 = {(a, c): P.L_G(S2, base, a, c, P.log_gamma_pepo(st, v, a, c)) for a, c in itertools.combinations(range(4), 2)}
        assert (P.D_stat(L2) - D0).abs().max() < 1e-9 and (P.D_stat(LG2) - P.D_stat(LG)).abs().max() < 1e-9
    lf = P.log_gamma_feat(torch.randn(I, 9, 16)); assert lf.diagonal(0, 1, 2).abs().max() == 0
    return '; '.join(out)

@test('U11 two-fact generating function == brute force over distinct 4-tuples (g3 D2 d2, and g2 arm F chi2)')
def _():
    for g, D, chi, filt in ((3, 2, 1, False), (2, 2, 2, True)):
        d = 2; _, T, O = rand_sites(1, g, d, D, chi, filt, gen); Pn = g * g
        fs = [dict(al=torch.rand(1, d, generator=gen), be=torch.rand(1, d, generator=gen), R=torch.rand(1, d, d, generator=gen), ws=torch.rand(1, Pn, generator=gen), wo=torch.rand(1, Pn, generator=gen)) for _ in range(2)]
        gf = P.gf_raster(T, O, g, fs)[0]
        tv, ov = brute_tables(T[0], O[0], g); Z = tv.prod(0).sum(); ov = ov.view(Pn, d, d, -1)
        X = [torch.einsum('i,pion->pon', f['al'][0], ov) for f in fs]; Y = [torch.einsum('i,pion->pon', f['be'][0], ov) for f in fs]; tot = 0.
        for m, nn_, m2, n2 in itertools.permutations(range(Pn), 4):
            rest = torch.ones_like(tv[0])
            for q in range(Pn):
                if q not in (m, nn_, m2, n2): rest = rest * tv[q]
            fa = torch.einsum('on,pn,op->n', X[0][m], Y[0][nn_], fs[0]['R'][0]) * fs[0]['ws'][0, m] * fs[0]['wo'][0, nn_]
            fc = torch.einsum('on,pn,op->n', X[1][m2], Y[1][n2], fs[1]['R'][0]) * fs[1]['ws'][0, m2] * fs[1]['wo'][0, n2]
            tot = tot + (rest * fa * fc).sum()
        e = abs(gf.item() - (tot / Z).item()) / (tot / Z).item(); assert e < 1e-10, (g, e)
    return f'last rel err {e:.1e}'

def brute_exact_product(M, z, n, p, a, c, k):
    """independent reference for L_exact on a product network with one-point marginals k [I,P,d,d]: explicit sum over all distinct
    (m, n, m', n') of ws_a(m) wo_a(n) x_a(m)^T R_a y_a(n) * ws_c(m') wo_c(n') x_c(m')^T R_c y_c(n'), no max shifts, no gf_raster"""
    I, Fn = n.shape[:2]; Pn = k.shape[1]; q1, q2, al, be, Rm, _ = M.text(n.flatten(0, 1), p.flatten(0, 1)); h, g = M.h(z), M.g(z)[..., 0]
    own = lambda q: torch.einsum('imd,ifd->ifm', h, q.view(I, Fn, -1)) + g[:, None]
    f1, f2 = own(q1), own(q2); base = torch.einsum('imd,ifd->ifm', h, M.E(n[..., 0])) + g[:, None]
    al, be, Rm = al.view(I, Fn, -1), be.view(I, Fn, -1), Rm.view(I, Fn, M.d, M.d); A = []
    for f in (a, c):
        x = torch.einsum('ij,imjo->imo', al[:, f], k); y = torch.einsum('ij,imjo->imo', be[:, f], k)
        A.append((f1[:, f] - base[:, f] / 2).exp()[:, :, None] * f2[:, f].exp()[:, None, :] * torch.einsum('imo,iop,inp->imn', x, Rm[:, f], y))
    t = torch.tensor(list(itertools.permutations(range(Pn), 4)))
    return (A[0][:, t[:, 0], t[:, 1]] * A[1][:, t[:, 2], t[:, 3]]).sum(-1).log()

@test('U11b L_exact vs an independent brute force over distinct 4-tuples: T1 (D=1 branch) and T2 prod=True (K1 of the D=2 network); T2 exact != prod')
def _():
    I = 2; z = P.cell_z(torch.randn(I, 9, 256), 3); n, p = item_facts(I); out = []
    for arm, prod in (('T1', False), ('T2', True), ('P1', False)):
        M = tiny(arm).eval()
        with torch.no_grad():
            for prm in M.parameters(): prm.add_(.1 * torch.randn_like(prm))
            if arm.startswith('T'): M.Wa.weight.normal_(); M.Wb.weight.normal_(); M.Wr.weight.normal_()
        got = P.L_exact(M, z, n, p, 0, 2, prod=prod)
        k = M.k1(z) if M.D == 1 else P.two_point(*M.sites(z)[:2], 3, 1, ckpt=False)[1].view(I, 9, M.d, M.d)
        ref = brute_exact_product(M, z, n, p, 0, 2, k); e = (got - ref).abs().max().item(); out.append(f'{arm}{"-prod" if prod else ""} {e:.1e}'); assert e < 1e-10, (arm, prod, e)
    M = tiny('T2').eval(); a = P.L_exact(M, z, n, p, 0, 1); b = P.L_exact(M, z, n, p, 0, 1, prod=True); assert torch.isfinite(a).all() and (a - b).abs().max() > 1e-6
    return 'abs err vs brute force: ' + ', '.join(out) + f'; T2 exact - prod {(a - b).abs().max():.2e}'

@test('U12 arm F at init: Z_F > 0, K positive and finite, score finite (v1 NaN bug)')
def _():
    for arm in ('T2F', 'T2F1', 'P2F'):
        M = tiny(arm); z = P.cell_z(torch.randn(2, 9, 256), 3); n, p = facts(2); lat = M.lattice(z)
        assert torch.isfinite(lat['logZ']).all() and (lat['Kh'] > 0).all() and torch.isfinite(M.score(z, n, p)).all(), arm

@test('U13 init: soft clamp reproduces the intended generators; 4x4 neighbour MI median >= .01 (P0 mark); off-diagonal operator mass')
def _():
    M = tiny('T2', g=4, KG=16); G0 = P.init_generators(16, 4, 2, .05, .1, torch.Generator().manual_seed(0))
    e = (P.CLAMP * torch.tanh(M.Om / P.CLAMP) - G0).abs().max().item(); assert e < 1e-9, e
    z = P.cell_z(torch.randn(4, 16, 256), 4); lat = M.lattice(z); _, pos = P.edges(4); mi = P.insertion_mi(lat['Kh'][:, pos])
    d = P.diagnostics(M, z, *facts(4)); assert mi.median() > .01, mi.median()
    return f'clamp(Om) - G0 {e:.1e}; 4x4 neighbour MI median {mi.median():.4f}, copy share {d["copy_share"]:.3f}, offdiag {d["offdiag"]:.3f}, copy contrast {d["copy_contrast"]:.2f}'

@test('U16 geometry arms (T1g, P1g): score == dense log-space double loop at perturbation .3 / .1 and with G ~ +-300 (fp64 and fp32 finite, no overflow); fact_sites glue')
def _():
    g = 3; I = 4; z = P.cell_z(torch.randn(I, 9, 256), g); n = torch.randint(0, 50, (I, 2)); p = torch.randint(1, 40, (I, 4)); out = []
    off = ~torch.eye(9, dtype=torch.bool).flatten()
    for arm in ('T1g', 'P1g'):
        for sc, big in ((.3, 1.), (.1, 1.), (.1, 150.)):
            torch.manual_seed(2); M = P.PEPO(50, 40, arm, g=g, d=4, KG=8).eval()
            with torch.no_grad():
                for prm in M.parameters(): prm.add_(sc * torch.randn_like(prm))
                M.rg[-1].weight.mul_(big); M.rg[-1].bias.mul_(big)
                S = M.score(z, n, p)
                q1, q2, al, be, R, r1 = M.text(n, p); (f1, f2), _, _ = M.unary(z, q1, q2); k = M.k1(z)
                x = torch.einsum('qi,bmio->qbmo', al, k); y = torch.einsum('qi,bmio->qbmo', be, k); xr = torch.einsum('qbmo,qop->qbmp', x, R)
                C = torch.einsum('qbmo,qbno->qbmn', xr, y); G = torch.einsum('mnk,qk->qmn', M.pg(P.pair_geom(P.cell_boxes(g)[None]))[0], r1)
                ref = torch.logsumexp((f1[..., :, None] + f2[..., None, :] + C.log() + G[:, None]).flatten(2)[..., off], -1) - math.log(72)
                e = (S - ref).abs().max().item()
                M32 = P.PEPO(50, 40, arm, g=g, d=4, KG=8).float().eval(); M32.load_state_dict({k_: v.float() for k_, v in M.state_dict().items()})
                S32 = M32.score(z.float(), n, p); e32 = ((S32.double() - S) .abs() / S.abs().clamp_min(1)).max().item()
                nf = torch.randint(0, 50, (I, 1, 2)); pf = torch.randint(1, 40, (I, 1, 4)); Sd = M.score(z, nf[:, 0], pf[:, 0]).diagonal()
                st = P.photo_state(M, z); Sf, _, _ = P.fact_sites(M, st, nf, pf); eg = (Sd - (torch.logsumexp(Sf[:, 0], -1) - math.log(72))).abs().max().item()
            out.append(f'{arm} sc {sc} G [{G.min():.0f}, {G.max():.0f}]: err {e:.1e}, fp32 rel {e32:.1e} finite {bool(torch.isfinite(S32).all())}, glue {eg:.1e}')
            assert e < 1e-9 and eg < 1e-9 and torch.isfinite(S32).all() and e32 < 1e-5, out[-1]
    return '; '.join(out)

@test('U14 one training step, every arm (synthetic data, g3): finite loss and gradients; grouping gradient reaches only phi/Om/theta/tau')
def _():
    N, ntr, g = 80, 60, 3; V = torch.ones(N, 36, dtype=torch.bool); tc = torch.cat([torch.randint(0, 50, (300, 2)), torch.randint(-1, 40, (300, 4))], 1); tc[:, 2] = tc[:, 2].clamp(min=1)
    fc = [random.Random(i).sample(range(300), 4) for i in range(N)]; cidx = torch.arange(N); XC = torch.randn(N, 9, 256).half()
    tasks = [P.Task(fc, tc, 'cap', V, cidx, ntr), P.Task(fc, tc, 'mix', V, cidx, ntr)]; E, _ = P.edges(g); grp = (torch.rand(N, len(E)), torch.rand(N, len(E)))
    arms = ['T2', 'T1', 'T2G', 'T2F', 'T2F1', 'T2N', 'T2X', 'T2c', 'T2S', 'T1g', 'P2', 'P1', 'P2G', 'P2F', 'P2N', 'P2X', 'P2c', 'P2S', 'P1g']
    if os.path.exists(os.path.join(P.COMB_SRC, 'joint.py')): arms += ['JC', 'JCn', 'JCC', 'JCCn', 'JCCtn', 'JCt', 'JCtn']
    msg = []
    for arm in arms:
        torch.manual_seed(0); M = P.build(arm, 50, 40, g) if arm.startswith('JC') else P.PEPO(50, 40, arm, g=g, d=4, KG=8); M.train(); rng, rng2 = random.Random(0), random.Random(1000)
        for t in tasks:
            l = t.loss(M, rng.sample(t.tri, 8), rng, XC, rng2, grp); l.backward(); assert torch.isfinite(l), arm
        bad = [k for k, v in M.named_parameters() if v.grad is not None and not torch.isfinite(v.grad).all()]; assert not bad, (arm, bad)
        msg.append(f'{arm} {l.item():.3f}')
    M = P.PEPO(50, 40, 'T2G', g=g, d=4, KG=8); z = P.cell_z(XC[:8], g); _, ax = M.score(z, *facts(8), aux=True)
    gl = M.grouping_loss(ax['lat']['Kh'], grp[0][:8], grp[1][:8]); gl.backward()
    got = {k.split('.')[0] for k, v in M.named_parameters() if v.grad is not None and v.grad.abs().sum() > 0}; assert got <= {'phi', 'Om', 'theta', 'logtau'}, got
    return '; '.join(msg)

@test('U15 parameter counts at production size (g8, d4, KG64): tree and MLP families, D1/D2, F')
def _():
    out = []
    for arm in ('T2', 'T1', 'T2F', 'T1g', 'P2', 'P1', 'P2F', 'P1g'):
        torch.manual_seed(0); M = P.PEPO(3001, 2001, arm, g=8); out.append(f'{arm} {sum(x.numel() for x in M.parameters()):,}')
    return '; '.join(out)

print('SUMMARY', sum(ok for _, ok in R), 'of', len(R), 'passed', flush=True)
sys.exit(0 if all(ok for _, ok in R) else 1)
