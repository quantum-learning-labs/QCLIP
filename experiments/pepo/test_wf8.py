"""wf8 tests for pepo.py: arm T2D (decoupled per-cell readout field, collapse fix) and T1D, and that every existing arm is unchanged.
Tiny synthetic data (g = 3 cells), CPU, float64 for the brute-force checks.
Run: DEV=cpu COMB_SRC=<dir with joint.py> PEPO_REF=<pepo.py of 63fbefb> [COMB=<real comb.pt>] python test_wf8.py <new workdir>     (exit 1 on failure)
With PEPO_REF, all existing arms (incl. T2N2 / T2NR) are trained end to end by the reference and by this pepo.py: steps.tsv bytes, best + last tensors
and the eval log records (minus wall time) must be identical."""
import os, sys, math, json, random, itertools, subprocess, importlib.util, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); PEPO = os.path.join(HERE, 'pepo.py'); sys.path.insert(0, HERE)
W = os.path.abspath(sys.argv[1]); os.makedirs(W, exist_ok=False)
COMB_SRC = os.environ.get('COMB_SRC', '/SAN/intelsys/discoviz/tlimback_qclip/comb'); REF = os.environ.get('PEPO_REF')
import pepo as P, n2pieces as NP
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 4)))
ok = True
def check(name, cond, extra=''):
    global ok; ok &= bool(cond); print(f'{"PASS" if cond else "FAIL"} {name} {extra}', flush=True)
def refuses(f, *a):
    try: f(*a); return False
    except AssertionError: return True

# ---------------------------------------------------------------- 1. parse_arm
OLD = ['T2', 'T1', 'T2G', 'T2F', 'T2F1', 'T2N', 'T2PS', 'T2X', 'T2c', 'T2S', 'T1g', 'P2', 'P1', 'P2G', 'P2F', 'P2N', 'P2X', 'P2c', 'P2S', 'P1g',
       'T2N2', 'T2NR', 'JC', 'JCn', 'JCC', 'JCCn', 'JCCtn', 'JCt', 'JCtn']
oD, o1 = P.parse_arm('T2D'), P.parse_arm('T1D')
check('parse T2D / T1D / P2D: field on, everything else as T2 / T1 / P2',
      oD.pop('field') is True and oD == P.parse_arm('T2') and o1.pop('field') is True and o1 == P.parse_arm('T1') and P.parse_arm('P2D').get('field') is True)
check('old arms have no field key', all('field' not in P.parse_arm(a) for a in OLD))
for bad in ('T2FD', 'T2DF1', 'T2N2D', 'T2DNR', 'T3D', 'T2Q'): check(f'refuse {bad}', refuses(P.parse_arm, bad))
R = None
if REF:
    spec = importlib.util.spec_from_file_location('pepo_ref', REF); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    check('reference parse_arm == new parse_arm on all old arms', all(R.parse_arm(a) == P.parse_arm(a) for a in OLD))
    check('reference refuses T2D (new arm)', refuses(R.parse_arm, 'T2D'))

# ---------------------------------------------------------------- 2. brute-force helpers (as test_pepo.py, float64)
def brute_tables(T, O, g):
    Pn = g * g; Dh, Dv = T.shape[1], T.shape[3]
    ch = torch.tensor(list(itertools.product(range(Dh), repeat=Pn - 1))); vv = torch.tensor(list(itertools.product(range(Dv), repeat=Pn - g)))
    H = ch.repeat_interleave(len(vv), 0); V = vv.repeat(len(ch), 1); zero = torch.zeros(len(H), dtype=torch.long); tv, ov = [], []
    for p in range(Pn):
        l = H[:, p - 1] if p > 0 else zero; r = H[:, p] if p < Pn - 1 else zero; u = V[:, p - g] if p >= g else zero; dn = V[:, p] if p < Pn - g else zero
        tv.append(T[p][l, r, u, dn]); ov.append(O[p][:, l, r, u, dn])
    return torch.stack(tv), torch.stack(ov)
def brute_K(T, O, g):
    tv, ov = brute_tables(T, O, g); Pn = g * g; Z = tv.prod(0).sum(); pi, pj = P.pair_order(g); K, K1 = [], []
    for a, b in zip(pi.tolist(), pj.tolist()):
        rest = torch.stack([tv[q] for q in range(Pn) if q not in (a, b)]).prod(0); K.append(torch.einsum('n,an,bn->ab', rest, ov[a], ov[b]) / Z)
    for a in range(Pn):
        rest = torch.stack([tv[q] for q in range(Pn) if q != a]).prod(0); K1.append(torch.einsum('n,an->a', rest, ov[a]) / Z)
    return torch.stack(K), torch.stack(K1), Z

g, Pn = 3, 9
def tiny(arm, **kw): torch.manual_seed(3); return P.PEPO(50, 40, arm, g=g, d=4, KG=8, **kw).eval()
def facts(Q, gen):
    n = torch.randint(0, 50, (Q, 2), generator=gen); p = torch.randint(-1, 40, (Q, 4), generator=gen); p[:, 0] = p[:, 0].clamp(min=1); return n, p
def perturb(M, sc, gen, field_sd=1.):
    """all parameters + sc N(0,1); psi's last layer random and rescaled so the field logits have SD field_sd on the global test photos z
    (w = 16 softmax then spans about [.05, 10]; an unscaled N(0,1) psi gives a one-hot field with exact zeros, 0/0 in relative errors)"""
    with torch.no_grad():
        for k, prm in M.named_parameters():
            if not k.startswith('psi'): prm.add_(sc * torch.randn(prm.shape, generator=gen, dtype=prm.dtype))
        if M.o['fam'] == 'T': M.Wa.weight.normal_(generator=gen); M.Wb.weight.normal_(generator=gen); M.Wr.weight.normal_(generator=gen)
        if hasattr(M, 'psi') and field_sd > 0:
            M.psi[3].weight.normal_(generator=gen); M.psi[3].bias.normal_(generator=gen); M.psi[3].weight.mul_(field_sd / M.psi(z).std()); M.psi[3].bias.mul_(field_sd)

torch.set_default_dtype(torch.float64)
gen = torch.Generator().manual_seed(11)
z = P.cell_z(torch.randn(3, Pn, 256, generator=gen), g); n, p = facts(3, gen)

# ---------------------------------------------------------------- 3. init: T2D == T2 (same seed), MI unchanged by the field
for a0, a1 in (('T2', 'T2D'), ('T1', 'T1D'), ('T2G', 'T2GD'), ('T2c', 'T2cD')):
    M0, M1 = tiny(a0), tiny(a1); s0, s1 = M0.state_dict(), M1.state_dict()
    extra = sorted(set(s1) - set(s0)); same = set(s0) <= set(s1) and all(torch.equal(s0[k], s1[k]) for k in s0)
    with torch.no_grad():
        S0, S1 = M0.score(z, n, p), M1.score(z, n, p); L0, L1 = M0.lattice(z), M1.lattice(z)
        w1 = M1.field(z)
    msg = f'extra params {extra}'
    cond = same and all(k.startswith('psi.') for k in extra) and torch.equal(w1, torch.ones_like(w1)) and torch.equal(S0, S1)
    if M0.D == 2:
        pos = P.edges(g)[1]; mi0, mib, miw = (P.insertion_mi(L0['Kh'][:, pos]), P.insertion_mi(L1['Kh_bond'][:, pos]), P.insertion_mi(L1['Kh'][:, pos]))
        cond &= torch.equal(L0['Kh'], L1['Kh_bond']) and torch.equal(L0['Kh'], L1['Kh']) and torch.equal(mi0, mib) and torch.equal(mi0, miw)
        msg += f'; neighbour MI median {mi0.median():.4f} (bond == weighted == {a0}, exact)'
    else: cond &= torch.equal(L0['k'], L1['k'])
    check(f'init: {a1} shares every {a0} tensor exactly, field w == 1 exactly, score and lattice bit-identical to {a0}', cond, msg)

# ---------------------------------------------------------------- 4. the field does not touch the bond network (any psi)
M0, M1 = tiny('T2'), tiny('T2D'); perturb(M1, 0., gen, field_sd=2.)
with torch.no_grad():
    L0, L1 = M0.lattice(z), M1.lattice(z); wf = M1.field(z)
cond = all(torch.equal(L0[k], L1[k2]) for k, k2 in (('Kh', 'Kh_bond'), ('K1', 'K1_bond'), ('logZ', 'logZ'), ('A', 'A'), ('w', 'w')))
check('field != 1 (psi perturbed only): bond K, K1, log Z, site tensors A and phi mixture w are exactly those of T2; weighted K differs',
      cond and (L1['Kh'] - L0['Kh']).abs().max() > 1e-3, f'field range [{wf.min():.3f}, {wf.max():.3f}], mean {wf.mean():.6f} (=1 per cell)')
check('field mean over the d^2 physical values is 1 per cell', (wf.mean(-1) - 1).abs().max() < 1e-12)
# gradient of the bond quantities w.r.t. psi is exactly zero; the score's is not
M1.zero_grad(); L1 = M1.lattice(z); (L1['Kh_bond'].sum() + L1['K1_bond'].sum() + L1['w'].sum()).backward()
check('d(bond K, K1, mixture)/d psi == 0 (no autograd path)', all(x.grad is None or x.grad.abs().max() == 0 for k, x in M1.named_parameters() if k.startswith('psi')))
M1.zero_grad(); M1.score(z, n, p).sum().backward()
check('d score / d psi != 0', any(x.grad is not None and x.grad.abs().max() > 0 for k, x in M1.named_parameters() if k.startswith('psi')))

# ---------------------------------------------------------------- 5. brute force: T2D on a 3 x 3 lattice (D = 2, d = 4), field inside the network
M = tiny('T2D'); perturb(M, .3, gen, field_sd=1.5); errs = []
with torch.no_grad():
    lat = M.lattice(z); T, O = M.sites_w(z); Tb, Ob = M.sites(z)[:2]; wf = M.field(z)
    for b in range(z.shape[0]):
        Kb, K1b, _ = brute_K(T[b], O[b], g)                                                    # field as a site tensor on the insertion legs, contracted by brute force
        errs.append(max(((Kb - lat['Kh'][b]).abs() / Kb.abs()).max().item(), ((K1b - lat['K1'][b]).abs() / K1b.abs()).max().item()))
    check('T2D: K and K1 (post-contraction weights) == brute-force contraction of the network with the field on the insertion legs (rel < 1e-10)', max(errs) < 1e-10, f'max rel err {max(errs):.1e}; field range [{wf.min():.3f}, {wf.max():.3f}]')
    Kb0, K1b0, Z0 = brute_K(Tb[0], Ob[0], g); _, _, Zw = brute_K(T[0], O[0], g)
    check('T2D: the field leaves Z unchanged (insertion legs only) and the bond K == brute force without the field',
          abs(Zw / Z0 - 1) < 1e-12 and ((Kb0 - lat['Kh_bond'][0]).abs() / Kb0).max() < 1e-10)
    # score == explicit sum over ordered pairs p1 != p2 of the brute-force K
    q1, q2, al, be, Rm, _ = M.text(n, p); (f1, f2), _, _ = M.unary(z, q1, q2); u = P.make_u(al, be, Rm)
    S = M.score(z, n, p); M.prodK = True; Sp = M.score(z, n, p); M.prodK = False; Sb, Spb = torch.zeros_like(S), torch.zeros_like(S)
    for b in range(z.shape[0]):
        Kb, K1b, _ = brute_K(T[b], O[b], g); Kd = P.dense_K(Kb[None], g)[0]; Kx = K1b[:, None, :, None] * K1b[None, :, None, :]
        for KK, out in ((Kd, Sb), (Kx, Spb)):
            C = torch.einsum('mnab,qab->qmn', KK, u)
            tot = sum((f1[:, b, m] + f2[:, b, k]).exp() * C[:, m, k] for m in range(Pn) for k in range(Pn) if m != k)
            out[:, b] = tot.log() - math.log(Pn * (Pn - 1))
    es, ep = (S - Sb).abs().max().item(), (Sp - Spb).abs().max().item()
    check('T2D score == brute-force sum over p1 != p2 (and prodK score == brute force with K1 (x) K1 of the weighted network)', es < 1e-10 and ep < 1e-10,
          f'abs err {es:.1e} / prodK {ep:.1e}; S in [{S.min():.2f}, {S.max():.2f}], pointer spread sd {f1.std():.2f}')
    # broad posterior (pointer logs x .002, many pairs contribute): pair_sum on the weighted K == brute force; top pair's share of the sum reported
    f1s, f2s = .002 * f1, .002 * f2; tot, sh, _ = P.pair_sum(lat['Kh'], f1s, f2s, u, g); Sbr = (tot.log() + sh); err, top = 0., 0.
    for b in range(z.shape[0]):
        Kb, _, _ = brute_K(T[b], O[b], g); C = torch.einsum('mnab,qab->qmn', P.dense_K(Kb[None], g)[0], u)
        terms = torch.stack([(f1s[:, b, m] + f2s[:, b, k]).exp() * C[:, m, k] for m in range(Pn) for k in range(Pn) if m != k], -1)
        err = max(err, (terms.sum(-1).log() - Sbr[:, b]).abs().max().item()); top = max(top, (terms.max(-1).values / terms.sum(-1)).max().item())
    check('T2D, broad pointers: pair_sum on the field-weighted K == brute force (rel 1e-12)', err < 1e-12 and top < .5, f'abs err {err:.1e}; largest single-pair share {top:.3f}')

# ---------------------------------------------------------------- 6. D = 1: T1D == T1's closed form with k -> w * k, == row scheme with the field on the insertions
M1, M0 = tiny('T1D'), tiny('T1'); perturb(M1, .3, gen, field_sd=1.5); M0.load_state_dict({k: v for k, v in M1.state_dict().items() if not k.startswith('psi')})
with torch.no_grad():
    S1 = M1.score(z, n, p); q1, q2, al, be, Rm, _ = M0.text(n, p); (f1, f2), _, _ = M0.unary(z, q1, q2); k0 = M0.k1(z); wf = M1.field(z)
    Sman = P.score_D1(k0 * wf.view_as(k0), f1, f2, al, be, Rm) - math.log(Pn * (Pn - 1))
    T, O = M1.sites_w(z); Kh, _, _ = P.two_point(T, O, g, 1, ckpt=False); tot, sh, _ = P.pair_sum(Kh, f1, f2, P.make_u(al, be, Rm), g); Srow = tot.log() + sh - math.log(Pn * (Pn - 1))
check('T1D == T1 closed form with x(p) from w_p * k_p (same tensors, rel 1e-12) == general row scheme at D = 1 with the field on the insertions',
      (S1 - Sman).abs().max() < 1e-10 and (S1 - Srow).abs().max() < 1e-10, f'{(S1 - Sman).abs().max():.1e} / {(S1 - Srow).abs().max():.1e}')

# ---------------------------------------------------------------- 7. L_exact for T2D (exact and prod) vs brute force over distinct 4-tuples of the weighted network
def item_facts(I, gen):
    n = torch.randint(0, 50, (I, 4, 2), generator=gen); n[:, :, 0] = n[:, :1, 0]; p = torch.randint(1, 40, (I, 4, 4), generator=gen); return n, p
I = 1; zi = z[:I]; ni, pi_ = item_facts(I, gen); M = tiny('T2D'); perturb(M, .1, gen, field_sd=1.5)
with torch.no_grad():
    got, gotp = P.L_exact(M, zi, ni, pi_, 0, 2), P.L_exact(M, zi, ni, pi_, 0, 2, prod=True)
    q1, q2, al, be, Rm, _ = M.text(ni.flatten(0, 1), pi_.flatten(0, 1)); h, gg = M.h(zi), M.g(zi)[..., 0]
    own = lambda q: torch.einsum('imd,ifd->ifm', h, q.view(I, 4, -1)) + gg[:, None]
    f1, f2 = own(q1), own(q2); base = torch.einsum('imd,ifd->ifm', h, M.E(ni[..., 0])) + gg[:, None]; ws, wo = f1 - base / 2, f2
    al, be, Rm = al.view(I, 4, -1), be.view(I, 4, -1), Rm.view(I, 4, 4, 4)
    T, O = M.sites_w(zi); tv, ov = brute_tables(T[0], O[0], g); Zb = tv.prod(0).sum(); ov = ov.view(Pn, 4, 4, -1)
    _, K1w, _ = brute_K(T[0], O[0], g); K1w = K1w.view(Pn, 4, 4)
    X = [torch.einsum('i,pion->pon', al[0, f], ov) for f in (0, 2)]; Y = [torch.einsum('i,pion->pon', be[0, f], ov) for f in (0, 2)]
    xk = [torch.einsum('i,pio->po', al[0, f], K1w) for f in (0, 2)]; yk = [torch.einsum('i,pio->po', be[0, f], K1w) for f in (0, 2)]
    tot, totp = 0., 0.
    for m, k, m2, k2 in itertools.permutations(range(Pn), 4):
        rest = torch.stack([tv[q] for q in range(Pn) if q not in (m, k, m2, k2)]).prod(0)
        wa = (ws[0, 0, m] + wo[0, 0, k] + ws[0, 2, m2] + wo[0, 2, k2]).exp()
        fa = torch.einsum('on,pn,op->n', X[0][m], Y[0][k], Rm[0, 0]); fc = torch.einsum('on,pn,op->n', X[1][m2], Y[1][k2], Rm[0, 2])
        tot = tot + wa * (rest * fa * fc).sum()
        totp = totp + wa * (xk[0][m] @ Rm[0, 0] @ yk[0][k]) * (xk[1][m2] @ Rm[0, 2] @ yk[1][k2])
    e, ep = abs(got[0].item() - (tot / Zb).log().item()), abs(gotp[0].item() - math.log(totp))
check('L_exact(T2D) == brute force over distinct 4-tuples of the network with the field (exact and product-projected)', e < 1e-9 and ep < 1e-9, f'abs err {e:.1e} / prod {ep:.1e}')

# ---------------------------------------------------------------- 8. readouts and diagnostics run; parameter count
M = tiny('T2D'); perturb(M, .1, gen, field_sd=1.)
with torch.no_grad():
    st = P.photo_state(M, z); S_, base_, v_ = P.fact_sites(M, st, *item_facts(3, gen)); dg = P.diagnostics(M, z, n, p)
need = ('mi_nbr_median', 'mi_nbr_median_w', 'field_entropy', 'field_logw_sd', 'copy_share', 'copy_share_cell_sd')
check('T2D readouts finite; diagnostics carry bond MI, weighted MI, field entropy, copy share and its per-cell SD', torch.isfinite(S_).all() and all(k in dg for k in need),
      ', '.join(f'{k} {dg.get(k, float("nan")):.4f}' for k in need))
with torch.no_grad(): dg0 = P.diagnostics(tiny('T2'), z, n, p)
check('T2 diagnostics keys unchanged (no field keys)', not any(k in dg0 for k in ('mi_nbr_median_w', 'field_entropy', 'copy_share_cell_sd')))
torch.set_default_dtype(torch.float32)
nn_r, nt_r = 50, 40
if os.environ.get('COMB') and os.path.exists(os.environ['COMB']):
    dd = torch.load(os.environ['COMB'], mmap=True, weights_only=False); nn_r, nt_r = dd['nn'], dd['nt']
cnt = lambda a: sum(x.numel() for x in P.build(a, nn_r, nt_r, 8).parameters())
c2, cD = cnt('T2'), cnt('T2D')
check('parameters: T2D within 5% of T2 (real vocab sizes when COMB is set)', abs(cD / c2 - 1) < .05, f'nn {nn_r} nt {nt_r}: T2 {c2}, T2D {cD} (+{cD - c2}, {100 * (cD / c2 - 1):.2f}%)')

# ---------------------------------------------------------------- 9. tiny data + run(): T2D / T1D end to end, resume identity; old arms bit-identical to the reference
N, ntr, nn_, nt = 60, 50, 50, 40; G = torch.Generator().manual_seed(0)
tc = torch.cat([torch.randint(0, nn_, (300, 2), generator=G), torch.randint(1, nt, (300, 4), generator=G)], 1)
tv_ = torch.cat([torch.randint(0, nn_, (300, 2), generator=G), torch.randint(1, nt, (300, 4), generator=G)], 1)
fc = [random.Random(i).sample(range(300), 4) for i in range(N)]; fv = [random.Random(1000 + i).sample(range(300), 3) for i in range(N)]
V = torch.ones(N, 36, dtype=torch.bool); X = torch.randn(N, Pn, 256, generator=G)
X = torch.cat([F.normalize(X[..., :128], dim=-1), F.normalize(X[..., 128:], dim=-1)], -1).half()
NE = len(P.edges(g)[1]); devm = torch.zeros(N, dtype=torch.bool); devm[[0, 3, 7, 11, 19, 52, 55]] = True
y = torch.rand(N, NE, generator=G).half(); w = (torch.rand(N, NE, generator=G) > .2).half(); w[devm] = 0
comb, cells, grpf, keepf, pcf = f'{W}/comb_t.pt', f'{W}/cells_t.pt', f'{W}/edges_t.pt', f'{W}/keep_t.pt', f'{W}/pieces_t.pt'
torch.save(dict(V=V, ntr=ntr, fc=fc, tc=tc, fv=fv, tv=tv_, nn=nn_, nt=nt), comb); torch.save(dict(X=X), cells); torch.save(dict(y=y, w=w), grpf); torch.save(dict(dev=devm, keep=~devm), keepf)
pr, pt, pp, gp = [], [], [], random.Random(7)
for i in range(N):
    if devm[i]: continue
    for f in fv[i][:2]:
        C = gp.sample(range(Pn), gp.randint(2, 6)); a, b = NP.split_cells(C, g); pc = torch.zeros(2, Pn, dtype=torch.bool); pc[0, a] = True; pc[1, b] = True
        pr.append(i); pt.append(f); pp.append(pc)
torch.save(dict(row=torch.tensor(pr, dtype=torch.int32), tid=torch.tensor(pt, dtype=torch.int32), piece=torch.stack(pp)), pcf)
base = dict(os.environ, DEV='cpu', STEPS='12', BS='8', CKPT_EVERY='5', KEEP=keepf, COMB_SRC=COMB_SRC, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'), GATHER='index')
for k in ('N2_PIECES', 'N2_LAMBDA', 'GRP', 'MAX_SEC', 'PEPO_TEST_SIGNAL_AFTER'): base.pop(k, None)
r = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/d', 'T2D:0', 'T1D:0'], env=base, capture_output=True, text=True)
recs = P.read_log(f'{W}/d/T2D_s0.log.jsonl') if os.path.exists(f'{W}/d/T2D_s0.log.jsonl') else []
check('run T2D + T1D end to end; T2D log has bond MI, weighted MI, held_prodK, field entropy', r.returncode == 0 and 'RUN DONE' in r.stdout and recs and all(k in recs[-1] for k in ('mi_nbr_median', 'mi_nbr_median_w', 'held_prodK', 'field_entropy')),
      (json.dumps({k: recs[-1].get(k) for k in ('mi_nbr_median', 'mi_nbr_median_w', 'field_entropy', 'copy_share', 'copy_share_cell_sd', 'held', 'held_prodK')}) if recs else '') + (r.stderr[-2000:] if r.returncode else ''))
if recs:
    mA = torch.load(f'{W}/d/T2D_s0_last.pt', weights_only=False)['model']
    check('T2D training moves the field (psi last layer no longer 0)', mA['psi.3.weight'].abs().max() > 0)
r = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/dr', 'T2D:0', 'T1D:0'], env=dict(base, PEPO_TEST_SIGNAL_AFTER='7:TERM', STOP_EXIT='3'), capture_output=True, text=True)
r2 = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/dr', 'T2D:0', 'T1D:0'], env=base, capture_output=True, text=True)
same = r.returncode == 3 and r2.returncode == 0
for a in ('T2D', 'T1D'):
    try:
        same &= P.read_steps(f'{W}/d/{a}_s0.steps.tsv') == P.read_steps(f'{W}/dr/{a}_s0.steps.tsv')
        A_, B_ = torch.load(f'{W}/d/{a}_s0_last.pt', weights_only=False)['model'], torch.load(f'{W}/dr/{a}_s0_last.pt', weights_only=False)['model']; same &= all(torch.equal(A_[k], B_[k]) for k in A_)
    except FileNotFoundError: same = False
check('T2D / T1D: stop by SIGTERM at step 7 + resume == uninterrupted (exact, GATHER=index)', same, f'rc {r.returncode} {r2.returncode}' + (r2.stderr[-1500:] if r2.returncode else ''))

r = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/sa', 'T2D:0'], env=dict(base, STOP_AT='7', STOP_EXIT='3'), capture_output=True, text=True)
r1 = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/sa', 'T2D:0'], env=dict(base, STOP_AT='7', STOP_EXIT='3'), capture_output=True, text=True)
ck = torch.load(f'{W}/sa/T2D_s0.ckpt.pt', weights_only=False) if os.path.exists(f'{W}/sa/T2D_s0.ckpt.pt') else {}
ok_sa = r.returncode == 3 and r1.returncode == 3 and ck.get('step') == 7 and not os.path.exists(f'{W}/sa/T2D_s0.pt') and 'STOP_AT 7' in r.stdout and 'already at step 7' in r1.stdout
ok_sa &= P.read_steps(f'{W}/sa/T2D_s0.steps.tsv') == P.read_steps(f'{W}/d/T2D_s0.steps.tsv')[:7]
check('STOP_AT=7 (STEPS=12 schedule): checkpoint at step 7, no final .pt, same 7 steps as the full run; relaunch with STOP_AT does nothing', ok_sa, f'rc {r.returncode} {r1.returncode} step {ck.get("step")}' + (r.stderr[-1000:] if r.returncode != 3 else ''))
r2 = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/sa', 'T2D:0'], env=base, capture_output=True, text=True)
same = r2.returncode == 0 and P.read_steps(f'{W}/sa/T2D_s0.steps.tsv') == P.read_steps(f'{W}/d/T2D_s0.steps.tsv')
A_, B_ = (torch.load(f'{W}/{x}/T2D_s0_last.pt', weights_only=False)['model'] for x in ('d', 'sa')) if same else ({}, {1: 1})
check('STOP_AT run continued without STOP_AT == uninterrupted run (exact)', same and all(torch.equal(A_[k], B_[k]) for k in A_), f'rc {r2.returncode}')

if R is not None:
    jobs = ['T2:0', 'T2N:0', 'T2PS:0', 'T2X:0', 'T2G:0', 'T2c:0', 'T2S:0', 'T1:0', 'T1g:0', 'T2N2:0', 'T2NR:0', 'P2:0'] + (['JCn:0', 'JCtn:0', 'JCCtn:0'] if os.path.exists(os.path.join(COMB_SRC, 'joint.py')) else [])
    for gat in ('select', 'index'):
        e = dict(base, GRP=grpf, GATHER=gat, N2_PIECES=pcf)
        ra = subprocess.run([sys.executable, REF, 'run', comb, cells, f'{W}/ref_{gat}'] + jobs, env=e, capture_output=True, text=True)
        rb = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/new_{gat}'] + jobs, env=e, capture_output=True, text=True)
        good, bad_ = ra.returncode == 0 and rb.returncode == 0, []
        for j in jobs:
            a = j.split(':')[0]
            if not good: break
            st_ok = open(f'{W}/ref_{gat}/{a}_s0.steps.tsv').read() == open(f'{W}/new_{gat}/{a}_s0.steps.tsv').read()
            mt_ok = all(all(torch.equal(x[k], y[k]) for k in x) and set(x) == set(y) for x, y in ((torch.load(f'{W}/ref_{gat}/{a}_s0{s}.pt', weights_only=False)['model'], torch.load(f'{W}/new_{gat}/{a}_s0{s}.pt', weights_only=False)['model']) for s in ('', '_last')))
            strip = lambda fn: [{k: v for k, v in r_.items() if k != 'sec'} for r_ in P.read_log(fn)]
            lg_ok = strip(f'{W}/ref_{gat}/{a}_s0.log.jsonl') == strip(f'{W}/new_{gat}/{a}_s0.log.jsonl')
            if not (st_ok and mt_ok and lg_ok): bad_.append((a, st_ok, mt_ok, lg_ok))
        check(f'existing arms bit-identical to the reference (GATHER={gat}: steps.tsv bytes, best + last tensors, eval log records minus wall time)', good and not bad_,
              f'{len(jobs)} arms; differ: {bad_}' + ('' if good else ra.stderr[-1500:] + rb.stderr[-1500:]))
else: print('SKIP reference comparison (PEPO_REF not set)', flush=True)
print('WF8 TEST', 'PASS' if ok else 'FAIL', flush=True); sys.exit(0 if ok else 1)
