"""wf8b tests for pepo.py: arm T2DO (the plan's "T2DS" = T2D + same-object two-insertion term with constructed regrouping negatives), dopairs.py helpers,
and that every existing arm (incl. T2D / T1D) is unchanged.  Tiny synthetic data (g = 3), CPU, float64 for the brute-force checks.
Run: DEV=cpu COMB_SRC=<dir with joint.py> PEPO_REF=<pepo.py of 414346f (cc82c0cb)> python test_wf8b.py <new workdir>     (exit 1 on failure)"""
import os, sys, math, json, random, itertools, subprocess, importlib.util, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); PEPO = os.path.join(HERE, 'pepo.py'); sys.path.insert(0, HERE)
W = os.path.abspath(sys.argv[1]); os.makedirs(W, exist_ok=False)
COMB_SRC = os.environ.get('COMB_SRC', '/SAN/intelsys/discoviz/tlimback_qclip/comb'); REF = os.environ.get('PEPO_REF')
import pepo as P, dopairs as DP
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 4)))
ok = True
def check(name, cond, extra=''):
    global ok; ok &= bool(cond); print(f'{"PASS" if cond else "FAIL"} {name} {extra}', flush=True)
def refuses(f, *a):
    try: f(*a); return False
    except AssertionError: return True

# ---------------------------------------------------------------- 1. parse_arm
OLD = ['T2', 'T1', 'T2G', 'T2F', 'T2F1', 'T2N', 'T2PS', 'T2X', 'T2c', 'T2S', 'T1g', 'P2', 'P1', 'P2G', 'P2F', 'P2N', 'P2X', 'P2c', 'P2S', 'P1g',
       'T2N2', 'T2NR', 'T2D', 'T1D', 'P2D', 'T2GD', 'T2cD', 'JC', 'JCn', 'JCC', 'JCCn', 'JCCtn', 'JCt', 'JCtn']
oO = P.parse_arm('T2DO')
check('parse T2DO == T2D + pairs', oO.pop('pairs') is True and oO == P.parse_arm('T2D'))
check('no other arm has the pairs key', all('pairs' not in P.parse_arm(a) for a in OLD))
for bad in ('T2DS', 'T2SD', 'T1DO', 'P2DO', 'T2O', 'T2GDO', 'T2DOG', 'T2DcO', 'T2ODS'): check(f'refuse {bad}', refuses(P.parse_arm, bad))
R = None
if REF:
    spec = importlib.util.spec_from_file_location('pepo_ref', REF); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    check('reference parse_arm == new parse_arm on all old arms (incl. T2D family)', all(R.parse_arm(a) == P.parse_arm(a) for a in OLD))

# ---------------------------------------------------------------- 2. dopairs helpers
check('box_cells: full box = 64 cells, one cell exactly, half-covered cell kept (share .5), less dropped',
      len(DP.box_cells((0, 0, 1, 1))) == 64 and DP.box_cells((.125, .125, .25, .25)) == [9] and DP.box_cells((0, 0, .0625, .125)) == [0] and DP.box_cells((0, 0, .06, .125)) == [])
cells = {0: [0, 1, 8, 9], 1: [2, 3], 2: [40, 41], 3: [0, 1], 4: [50]}; noun = {0: 7, 1: 7, 2: 7, 3: 9, 4: 7}
src = {10: [(0, 1)], 11: [(0, 2)], 12: [(1, 4)], 13: [(0, 4), (2, 3)]}
tri = DP.triples_of_row(cells, noun, src)
exp_ = {(10, 11, 0): [(1, 1), (2, 1), (4, 1)], (10, 13, 0): [(1, 1), (4, 1)], (11, 13, 0): [(1, 1), (4, 1)]}   # Y=2 is a subject of 13; Y=3 lies inside X (overlap 1) -> out
check('triples_of_row: shared-subject triples, false-regrouping Ys only, overlap rule, same-noun-first', {(a, c, x): ys for a, c, x, ys in tri} == exp_, str(tri))
tri3 = DP.triples_of_row({0: list(range(8)), 1: [6, 7, 20], 2: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]}, {0: 1, 1: 1, 2: 1}, {10: [(0, 5)], 11: [(0, 5)]})
check('triples_of_row: Y mostly inside X (2 of 3 cells) and X mostly inside Y are both refused', tri3 == [], str(tri3))
tri2 = DP.triples_of_row({0: [0, 1], 1: [5]}, {0: 1, 1: 2}, {10: [(0, 1)], 11: [(0, 1)]})
check('triples_of_row: other-noun Ys kept when no same-noun Y exists (kind 0)', tri2 == [(10, 11, 0, [(1, 0)])], str(tri2))
check('triples_of_row: X with < 2 cells gives no triple', DP.triples_of_row({0: [0], 1: [5]}, {0: 1, 1: 1}, {10: [(0, 1)], 11: [(0, 1)]}) == [])

# ---------------------------------------------------------------- 3. brute force (as test_wf8, float64)
def brute_tables(T, O, g):
    Pn = g * g; Dh, Dv = T.shape[1], T.shape[3]
    ch = torch.tensor(list(itertools.product(range(Dh), repeat=Pn - 1))); vv = torch.tensor(list(itertools.product(range(Dv), repeat=Pn - g)))
    H = ch.repeat_interleave(len(vv), 0); V = vv.repeat(len(ch), 1); zero = torch.zeros(len(H), dtype=torch.long); tv, ov = [], []
    for p in range(Pn):
        l = H[:, p - 1] if p > 0 else zero; r = H[:, p] if p < Pn - 1 else zero; u = V[:, p - g] if p >= g else zero; dn = V[:, p] if p < Pn - g else zero
        tv.append(T[p][l, r, u, dn]); ov.append(O[p][:, l, r, u, dn])
    return torch.stack(tv), torch.stack(ov)

g, Pn = 3, 9
def tiny(arm): torch.manual_seed(3); return P.PEPO(50, 40, arm, g=g, d=4, KG=8).eval()
def perturb(M, sc, gen, z, field_sd=1.5):
    with torch.no_grad():
        for k, prm in M.named_parameters():
            if not k.startswith('psi'): prm.add_(sc * torch.randn(prm.shape, generator=gen, dtype=prm.dtype))
        M.Wa.weight.normal_(generator=gen); M.Wb.weight.normal_(generator=gen); M.Wr.weight.normal_(generator=gen)
        if hasattr(M, 'psi'):
            M.psi[3].weight.normal_(generator=gen); M.psi[3].bias.normal_(generator=gen); M.psi[3].weight.mul_(field_sd / M.psi(z).std()); M.psi[3].bias.mul_(field_sd)
torch.set_default_dtype(torch.float64)
gen = torch.Generator().manual_seed(21)
z = P.cell_z(torch.randn(3, Pn, 256, generator=gen), g)

# 3a. gf_raster2 == gf_raster (forward exact; gradients with / without checkpointing)
M = tiny('T2D'); perturb(M, .3, gen, z); T, O = M.sites_w(z); B = T.shape[0]
def rand_facts(nf, req=False):
    fs = []
    for _ in range(nf):
        f = dict(al=torch.rand(B, 4, generator=gen) + .1, be=torch.rand(B, 4, generator=gen) + .1, R=torch.rand(B, 4, 4, generator=gen) + .1,
                 ws=torch.rand(B, Pn, generator=gen), wo=torch.rand(B, Pn, generator=gen))
        if req: f = {k: v.requires_grad_() for k, v in f.items()}
        fs.append(f)
    return fs
with torch.no_grad():
    for nf in (1, 2):
        fs = rand_facts(nf); a_, b_, c_ = P.gf_raster(T, O, g, fs), P.gf_raster2(T, O, g, fs), P.gf_raster2(T, O, g, fs, ckpt=False)
        check(f'gf_raster2 == gf_raster exactly (nf {nf}, no grad)', torch.equal(a_, b_) and torch.equal(a_, c_), f'{a_.tolist()}')
fs = rand_facts(2, True); Tq, Oq = T.detach().clone().requires_grad_(), O.detach().clone().requires_grad_()
ga = torch.autograd.grad(P.gf_raster(Tq, Oq, g, fs).log().sum(), [Tq, Oq] + [v for f in fs for v in f.values()])
gb = torch.autograd.grad(P.gf_raster2(Tq, Oq, g, fs, ckpt=True).log().sum(), [Tq, Oq] + [v for f in fs for v in f.values()])
err = max(((x - y).abs().max() / x.abs().max().clamp_min(1e-300)).item() for x, y in zip(ga, gb))
check('gf_raster2 with row checkpointing: gradients == gf_raster (rel 1e-12) for sites, weights, alpha, beta, R', err < 1e-12, f'max rel err {err:.1e}')

# 3b. pair_logits vs brute force over distinct 4-tuples, field on, masked subject weights; exact and product-projected networks
def mk_mask(cs): m = torch.zeros(Pn, dtype=torch.bool); m[cs] = True; return m
mX = torch.stack([mk_mask([0, 1, 3, 4]), mk_mask([4, 5])]); mY = torch.stack([mk_mask([7, 8]), mk_mask([0])])
E = 2; ze = z[:E]; M = tiny('T2DO'); perturb(M, .1, gen, ze)
qa = torch.tensor([[3, 9, 5, 6, -1, -1], [11, 2, 7, -1, -1, -1]]); qc = torch.tensor([[3, 14, 8, 1, 2, -1], [11, 30, 4, 4, -1, -1]])
with torch.no_grad():
    T, O = M.sites_w(ze); h, gg = M.h(ze), M.g(ze)[..., 0]; Lg = P.pair_logits(M, T, O, h, gg, qa, qc, mX, mY)
    K1 = P.two_point(T, O, g, 1)[1]; Lp = P.pair_logits(M, K1.new_ones(E, Pn, 1, 1, 1, 1), K1.reshape(E, Pn, -1, 1, 1, 1, 1), h, gg, qa, qc, mX, mY)
    q = torch.cat([qa, qc]); q1, q2, al, be, Rm, _ = M.text(q[:, :2], q[:, 2:]); hh, g2 = torch.cat([h, h]), torch.cat([gg, gg])
    f1 = torch.einsum('bmd,bd->bm', hh, q1) + g2; f2 = torch.einsum('bmd,bd->bm', hh, q2) + g2; base = torch.einsum('bmd,bd->bm', hh, M.E(q[:, 0])) + g2
    ws, wo = f1 - base / 2, f2; err, errp = 0., 0.
    for e in range(E):
        tv, ov = brute_tables(T[e], O[e], g); Zb = tv.prod(0).sum(); ov = ov.view(Pn, 4, 4, -1); K1e = K1[e].view(Pn, 4, 4)
        for col, (ma, mc) in enumerate(((mX[e], mX[e]), (mX[e], mY[e]), (mY[e], mX[e]))):
            tot, totp = 0., 0.
            for m, k, m2, k2 in itertools.permutations(range(Pn), 4):
                if not (ma[m] and mc[m2]): continue
                rest = torch.stack([tv[x] for x in range(Pn) if x not in (m, k, m2, k2)]).prod(0)
                wt = (ws[e, m] + wo[e, k] + ws[E + e, m2] + wo[E + e, k2]).exp()
                fa = torch.einsum('i,j,op,ion,jpn->n', al[e], be[e], Rm[e], ov[m], ov[k]); fc = torch.einsum('i,j,op,ion,jpn->n', al[E + e], be[E + e], Rm[E + e], ov[m2], ov[k2])
                tot = tot + wt * (rest * fa * fc).sum()
                xa = torch.einsum('i,io->o', al[e], K1e[m]) @ Rm[e] @ torch.einsum('i,io->o', be[e], K1e[k])
                xc = torch.einsum('i,io->o', al[E + e], K1e[m2]) @ Rm[E + e] @ torch.einsum('i,io->o', be[E + e], K1e[k2])
                totp = totp + wt * xa * xc
            err = max(err, abs(Lg[e, col].item() - (tot / Zb).log().item())); errp = max(errp, abs(Lp[e, col].item() - math.log(totp)))
check('pair_logits == brute force over distinct 4-tuples (subjects restricted to the assigned instances, field on), all 3 assignments; prodK too',
      err < 1e-9 and errp < 1e-9, f'abs err {err:.1e} / prodK {errp:.1e}; logits {Lg.tolist()}')
fam_t = torch.equal(base, f1)
check('family T: base == f1 (noun-only subject pointer), so subject weights are exp(f1 / 2)', fam_t)

# 3c. gradients of the pair term reach the bonds, the field, the text and the pointers; finite; checkpointing changes nothing
def pair_grads(ck):
    M.zero_grad(); lat = M.lattice(ze); L = P.pair_logits(M, lat['T'], lat['Ow'], M.h(ze), M.g(ze)[..., 0], qa, qc, mX, mY, ckpt=ck)
    F.cross_entropy(L, torch.zeros(E, dtype=torch.long)).backward(); return {k: x.grad.clone() for k, x in M.named_parameters() if x.grad is not None}
g1, g0 = pair_grads(True), pair_grads(False)
nz = lambda pre: any(v.abs().max() > 0 for k, v in g1.items() if k.startswith(pre))
check('pair-term gradient is finite and nonzero on phi, Om (bonds), psi (field), Wa / Wb / Wr (text), h / g / E (pointers)',
      all(torch.isfinite(v).all() for v in g1.values()) and all(nz(x) for x in ('phi', 'Om', 'psi', 'Wa', 'Wb', 'Wr', 'h', 'g', 'E')), str(sorted(g1)))
check('pair-term gradient with row checkpointing == without (rel 1e-12)', set(g1) == set(g0) and max(((g1[k] - g0[k]).abs().max() / g0[k].abs().max().clamp_min(1e-300)).item() for k in g1) < 1e-12)
with torch.no_grad():
    lat = M.lattice(ze); T_, O_ = M.sites_w(ze)
check('T2DO lattice carries T, Ow == sites_w(z) exactly; T2D lattice does not', torch.equal(lat['T'], T_) and torch.equal(lat['Ow'], O_) and 'T' not in tiny('T2D').lattice(ze))
s0, s1 = tiny('T2D').state_dict(), tiny('T2DO').state_dict()
check('T2DO init == T2D init (same keys, every tensor equal)', set(s0) == set(s1) and all(torch.equal(s0[k], s1[k]) for k in s0))
torch.set_default_dtype(torch.float32)

# ---------------------------------------------------------------- 4. tiny data + Task helpers + run()
N, ntr, nn_, nt = 60, 50, 50, 40; G = torch.Generator().manual_seed(0)
tc = torch.cat([torch.randint(0, nn_, (300, 2), generator=G), torch.randint(1, nt, (300, 4), generator=G)], 1)
tv_ = torch.cat([torch.randint(0, nn_, (300, 2), generator=G), torch.randint(1, nt, (300, 4), generator=G)], 1)
fc = [random.Random(i).sample(range(300), 4) for i in range(N)]; fv = [random.Random(1000 + i).sample(range(300), 3) for i in range(N)]
V = torch.ones(N, 36, dtype=torch.bool); X = torch.randn(N, Pn, 256, generator=G)
X = torch.cat([F.normalize(X[..., :128], dim=-1), F.normalize(X[..., 128:], dim=-1)], -1).half()
devm = torch.zeros(N, dtype=torch.bool); devm[[0, 3, 7, 11, 19, 52, 55]] = True
comb, cellsf, keepf, pairf, pairbad = f'{W}/comb_t.pt', f'{W}/cells_t.pt', f'{W}/keep_t.pt', f'{W}/pairs_t.pt', f'{W}/pairs_bad.pt'
torch.save(dict(V=V, ntr=ntr, fc=fc, tc=tc, fv=fv, tv=tv_, nn=nn_, nt=nt), comb); torch.save(dict(X=X), cellsf); torch.save(dict(dev=devm, keep=~devm), keepf)
def make_table(rows_ok):
    gp = random.Random(5); nm, nrow_of, T_ = [], [], dict(trow=[], ta=[], tc=[], tx=[], ty0=[], ty1=[]); TY, TK = [], []
    def node(i, cs): m = torch.zeros(Pn, dtype=torch.bool); m[cs] = True; nm.append(m); nrow_of.append(i); return len(nm) - 1
    for i in rows_ok:
        for (a, c) in ((fv[i][0], fv[i][1]), (fv[i][1], fv[i][2]))[:gp.randint(1, 2)]:
            T_['trow'].append(i); T_['ta'].append(a); T_['tc'].append(c); T_['tx'].append(node(i, gp.sample(range(Pn), gp.randint(2, 4)))); T_['ty0'].append(len(TY))
            for _ in range(gp.randint(1, 3)): TY.append(node(i, gp.sample(range(Pn), gp.randint(1, 3)))); TK.append(gp.randint(0, 1))
            T_['ty1'].append(len(TY))
    o = {k: torch.tensor(v, dtype=torch.int32) for k, v in T_.items()}
    o.update(nmask=torch.stack(nm), nrow_of=torch.tensor(nrow_of, dtype=torch.int32), nnode=torch.zeros(len(nm), dtype=torch.int16), ty=torch.tensor(TY, dtype=torch.int32),
             tykind=torch.tensor(TK, dtype=torch.int8), nrow=N)
    return o
PT = make_table([i for i in range(N) if not devm[i] and i % 3 != 1]); torch.save(PT, pairf); torch.save(make_table([0, 2, 4]), pairbad)
cidx = torch.arange(N)
tk = P.Task(fv, tv_, 'mix', V, cidx, ntr, devm); cov = tk.set_pairs(PT, Pn)
check('set_pairs: coverage = share of train photos with a triple', abs(cov - sum(i in tk.prow for i in tk.tri) / len(tk.tri)) < 1e-12 and 0 < cov < 1, f'cov {cov:.3f}')
check('set_pairs refuses dev rows (F1)', refuses(P.Task(fv, tv_, 'mix', V, cidx, ntr, devm).set_pairs, torch.load(pairbad, weights_only=False), Pn))
check('set_pairs refuses a wrong cell count', refuses(P.Task(fv, tv_, 'mix', V, cidx, ntr, devm).set_pairs, PT, 64))
bad = dict(PT, ta=PT['ta'].clone()); bad['ta'][0] = [x for x in range(300) if x not in fv[int(PT['trow'][0])]][0]
check('set_pairs refuses a fact that is not on its row', refuses(P.Task(fv, tv_, 'mix', V, cidx, ntr, devm).set_pairs, bad, Pn))
ix = tk.tri[:20]; d1, d2 = tk.pair_draw(ix, random.Random(4), 5), tk.pair_draw(ix, random.Random(4), 5)
check('pair_draw: deterministic per rng, at most cap, only photos with a triple, batch order',
      d1 == d2 and len(d1) == min(5, sum(i in tk.prow for i in ix)) and all(ix[j] in tk.prow for j, *_ in d1) and [x[0] for x in d1] == sorted(x[0] for x in d1), str(d1[:2]))

# lambda rule in-process: no torch rng draw, model mode restored, value within the clip range
Mc = P.PEPO(nn_, nt, 'T2DO', g=g).to(P.dev); Mc.train(); tks = [P.Task(fc, tc, 'cap', V, cidx, ntr, devm), tk]; os.environ.pop('DO_LAMBDA', None)
rs = torch.get_rng_state(); lam0 = P.do_calibrate(Mc, tks, X, None, 0, 8)
check('do_calibrate: lambda in [.1, 10], torch rng state untouched, train mode restored, all grads left None', .1 <= lam0 <= 10 and torch.equal(rs, torch.get_rng_state())
      and Mc.training and all(x.grad is None for x in Mc.parameters()), f'lambda {lam0:.4g}')
# zero-weighted pair branch: its own gradient is exactly 0; adding it to the main loss moves the main gradient only at rounding level (accumulation order)
Mc.train(); torch.manual_seed(0); ix8 = tk.tri[:8]; ps_ = [x for x in Mc.parameters()]
st_ = torch.get_rng_state(); lm_, lp_ = tk.loss(Mc, ix8, random.Random(1), X, random.Random(2), None, parts=True); ga = torch.autograd.grad(lm_, ps_, retain_graph=True, allow_unused=True)
g0 = torch.autograd.grad(0.0 * lp_, ps_, retain_graph=True, allow_unused=True); gb = torch.autograd.grad(lm_ + 0.0 * lp_, ps_, allow_unused=True)
z0 = all(x is None or x.abs().max() == 0 for x in g0)
dg = max(((x - y).abs().max() / x.abs().max().clamp_min(1e-30)).item() for x, y in zip(ga, gb) if x is not None)
check('zero-weighted pair branch: its gradient is exactly 0 on every parameter; main gradient with the branch in the graph == without to rounding (rel < 1e-5)', z0 and dg < 1e-5, f'max rel diff {dg:.1e} (exactly 0: {dg == 0})')
base = dict(os.environ, DEV='cpu', STEPS='12', BS='8', CKPT_EVERY='5', KEEP=keepf, COMB_SRC=COMB_SRC, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'), GATHER='index')
for k in ('N2_PIECES', 'N2_LAMBDA', 'GRP', 'MAX_SEC', 'PEPO_TEST_SIGNAL_AFTER', 'DO_PAIRS', 'DO_LAMBDA', 'DO_NPAIR', 'STOP_AT'): base.pop(k, None)
run = lambda out, jobs, **e: subprocess.run([sys.executable, PEPO, 'run', comb, cellsf, f'{W}/{out}'] + jobs, env=dict(base, **e), capture_output=True, text=True)
r = run('nop', ['T2DO:0'])
check('run refuses T2DO without DO_PAIRS', r.returncode != 0 and 'DO_PAIRS' in r.stderr)
r = run('do', ['T2DO:0', 'T2D:0'], DO_PAIRS=pairf, DO_NPAIR='4')
recs = P.read_log(f'{W}/do/T2DO_s0.log.jsonl') if os.path.exists(f'{W}/do/T2DO_s0.log.jsonl') else []
recD = P.read_log(f'{W}/do/T2D_s0.log.jsonl') if os.path.exists(f'{W}/do/T2D_s0.log.jsonl') else []
lam = recs[-1].get('do_lambda') if recs else None
ph = recs[-1].get('pair_held', {}) if recs else {}
check('run T2DO (auto lambda) + T2D end to end; T2DO log has do_lambda, pair_train, pair_held (K and prodK); T2D log has pair_held only',
      r.returncode == 0 and 'RUN DONE' in r.stdout and lam is not None and .1 <= lam <= 10 and 'pair_train' in recs[-1]
      and all(k in ph for k in ('n', 'loss', 'loss_prodK', 'acc', 'margin', 'margin_prodK')) and recD and 'pair_held' in recD[-1] and 'do_lambda' not in recD[-1],
      (json.dumps({k: recs[-1].get(k) for k in ('do_lambda', 'pair_train', 'pair_held')}) if recs else '') + ' | ' + ' '.join(l for l in r.stdout.splitlines() if '[DO]' in l)[:600]
      + (r.stderr[-2000:] if r.returncode else ''))
ck_do = torch.load(f'{W}/do/T2DO_s0.ckpt.pt', weights_only=False) if os.path.exists(f'{W}/do/T2DO_s0.ckpt.pt') else {}
check('T2DO checkpoint stores the lambda; T2D checkpoint has none', ck_do.get('do_lambda') == lam and 'do_lambda' not in torch.load(f'{W}/do/T2D_s0.ckpt.pt', weights_only=False))
# lambda = 0: (i) with no pair contraction (DO_NPAIR 0) T2DO == T2D exactly: the aux path, the lattice extras and the loss wiring change nothing;
# (ii) with the contraction in the graph (zero weight) the run agrees with T2D to float rounding only: the zero-valued backward branch changes the autograd
# accumulation order (1-ulp differences, deterministic per host; found 1 Jan, debug jobs 8158942 / 8158983), not the batches or the gradients' content.
r00 = run('do00', ['T2DO:0'], DO_PAIRS=pairf, DO_NPAIR='0', DO_LAMBDA='0'); r0 = run('do0', ['T2DO:0'], DO_PAIRS=pairf, DO_NPAIR='4', DO_LAMBDA='0'); rD = run('d', ['T2D:0'])
same = r00.returncode == 0 and rD.returncode == 0
if same:
    same &= open(f'{W}/do00/T2DO_s0.steps.tsv').read() == open(f'{W}/d/T2D_s0.steps.tsv').read()
    for s_ in ('', '_last'):
        A_, B_ = torch.load(f'{W}/do00/T2DO_s0{s_}.pt', weights_only=False)['model'], torch.load(f'{W}/d/T2D_s0{s_}.pt', weights_only=False)['model']; same &= set(A_) == set(B_) and all(torch.equal(A_[k], B_[k]) for k in A_)
check('T2DO with DO_LAMBDA=0, DO_NPAIR=0 == T2D exactly (steps.tsv bytes, best + last tensors)', same, (r00.stderr[-1500:] + rD.stderr[-1500:]) if not same else '')
close, info = r0.returncode == 0 and rD.returncode == 0, ''
if close:
    sa, sb = P.read_steps(f'{W}/do0/T2DO_s0.steps.tsv'), P.read_steps(f'{W}/d/T2D_s0.steps.tsv'); dl = max(abs(x - y) for a_, b_ in zip(sa, sb) for x, y in zip(a_[1:], b_[1:]))
    A_, B_ = torch.load(f'{W}/do0/T2DO_s0_last.pt', weights_only=False)['model'], torch.load(f'{W}/d/T2D_s0_last.pt', weights_only=False)['model']
    dt = max((A_[k].double() - B_[k].double()).abs().max().item() for k in A_ if A_[k].is_floating_point())
    close &= len(sa) == len(sb) == 12 and dl < 1e-5 and dt < 12 * 2e-3; info = f'max |loss diff| {dl:.1e}, max |tensor diff| {dt:.1e} (AdamW moves an entry <= lr 2e-3 per step)'
check('T2DO with DO_LAMBDA=0 and the contraction in the graph == T2D to float rounding (losses 1e-5 over 12 steps; tensors within the AdamW step bound): same batches, no leak', close, info)
# T2D with DO_PAIRS (held diagnostic only) == T2D without
same = r.returncode == 0 and rD.returncode == 0
if same:
    same &= open(f'{W}/do/T2D_s0.steps.tsv').read() == open(f'{W}/d/T2D_s0.steps.tsv').read()
    for s in ('', '_last'):
        A_, B_ = torch.load(f'{W}/do/T2D_s0{s}.pt', weights_only=False)['model'], torch.load(f'{W}/d/T2D_s0{s}.pt', weights_only=False)['model']; same &= all(torch.equal(A_[k], B_[k]) for k in A_)
    strip = lambda fn: [{k: v for k, v in r_.items() if k not in ('sec', 'pair_held')} for r_ in P.read_log(fn)]
    same &= strip(f'{W}/do/T2D_s0.log.jsonl') == strip(f'{W}/d/T2D_s0.log.jsonl')
check('T2D with DO_PAIRS set (held pair diagnostic) == T2D without: steps.tsv bytes, tensors, log records minus pair_held / wall time', same)
# lambda > 0 changes training; stop + resume identity for T2DO (lambda restored from the checkpoint)
diff = os.path.exists(f'{W}/do/T2DO_s0.steps.tsv') and open(f'{W}/do/T2DO_s0.steps.tsv').read() != open(f'{W}/d/T2D_s0.steps.tsv').read()
check('T2DO with lambda > 0 trains differently from T2D', diff)
r1 = run('dor', ['T2DO:0'], DO_PAIRS=pairf, DO_NPAIR='4', PEPO_TEST_SIGNAL_AFTER='7:TERM', STOP_EXIT='3'); r2 = run('dor', ['T2DO:0'], DO_PAIRS=pairf, DO_NPAIR='4')
same = r1.returncode == 3 and r2.returncode == 0 and os.path.exists(f'{W}/do/T2DO_s0_last.pt')
if same:
    same &= P.read_steps(f'{W}/do/T2DO_s0.steps.tsv') == P.read_steps(f'{W}/dor/T2DO_s0.steps.tsv')
    A_, B_ = torch.load(f'{W}/do/T2DO_s0_last.pt', weights_only=False)['model'], torch.load(f'{W}/dor/T2DO_s0_last.pt', weights_only=False)['model']; same &= all(torch.equal(A_[k], B_[k]) for k in A_)
    same &= P.read_log(f'{W}/dor/T2DO_s0.log.jsonl')[-1].get('do_lambda') == lam and '[DO] T2DO:0 lambda' in r2.stdout and 'lambda rule' not in r2.stdout
check('T2DO: SIGTERM at step 7 + resume == uninterrupted (exact, GATHER=index); lambda restored from the checkpoint, not recalibrated', same,
      f'rc {r1.returncode} {r2.returncode}' + (r2.stderr[-1500:] if r2.returncode else ''))

# ---------------------------------------------------------------- 5. existing arms bit-identical to the reference (cc82c0cb), DO_PAIRS unset
if R is not None:
    NE = len(P.edges(g)[1]); y = torch.rand(N, NE, generator=G).half(); w = (torch.rand(N, NE, generator=G) > .2).half(); w[devm] = 0; grpf = f'{W}/edges_t.pt'; torch.save(dict(y=y, w=w), grpf)
    import n2pieces as NP
    pr, pt, pp, gp = [], [], [], random.Random(7)
    for i in range(N):
        if devm[i]: continue
        for f in fv[i][:2]:
            C = gp.sample(range(Pn), gp.randint(2, 6)); a, b = NP.split_cells(C, g); pc = torch.zeros(2, Pn, dtype=torch.bool); pc[0, a] = True; pc[1, b] = True; pr.append(i); pt.append(f); pp.append(pc)
    pcf = f'{W}/pieces_t.pt'; torch.save(dict(row=torch.tensor(pr, dtype=torch.int32), tid=torch.tensor(pt, dtype=torch.int32), piece=torch.stack(pp)), pcf)
    jobs = ['T2:0', 'T2D:0', 'T1D:0', 'T2GD:0', 'T2N:0', 'T2PS:0', 'T2X:0', 'T2G:0', 'T2c:0', 'T2S:0', 'T1:0', 'T1g:0', 'T2N2:0', 'T2NR:0', 'P2:0'] + (['JCn:0', 'JCtn:0', 'JCCtn:0'] if os.path.exists(os.path.join(COMB_SRC, 'joint.py')) else [])
    for gat in ('select', 'index'):
        e = dict(base, GRP=grpf, GATHER=gat, N2_PIECES=pcf)
        ra = subprocess.run([sys.executable, REF, 'run', comb, cellsf, f'{W}/ref_{gat}'] + jobs, env=e, capture_output=True, text=True)
        rb = subprocess.run([sys.executable, PEPO, 'run', comb, cellsf, f'{W}/new_{gat}'] + jobs, env=e, capture_output=True, text=True)
        good, bad_ = ra.returncode == 0 and rb.returncode == 0, []
        for j in jobs:
            a = j.split(':')[0]
            if not good: break
            st_ok = open(f'{W}/ref_{gat}/{a}_s0.steps.tsv').read() == open(f'{W}/new_{gat}/{a}_s0.steps.tsv').read()
            mt_ok = all(all(torch.equal(x[k], y_[k]) for k in x) and set(x) == set(y_) for x, y_ in ((torch.load(f'{W}/ref_{gat}/{a}_s0{s}.pt', weights_only=False)['model'], torch.load(f'{W}/new_{gat}/{a}_s0{s}.pt', weights_only=False)['model']) for s in ('', '_last')))
            strip = lambda fn: [{k: v for k, v in r_.items() if k != 'sec'} for r_ in P.read_log(fn)]
            lg_ok = strip(f'{W}/ref_{gat}/{a}_s0.log.jsonl') == strip(f'{W}/new_{gat}/{a}_s0.log.jsonl')
            if not (st_ok and mt_ok and lg_ok): bad_.append((a, st_ok, mt_ok, lg_ok))
        check(f'existing arms (incl. T2D, T1D, T2GD) bit-identical to cc82c0cb (GATHER={gat}: steps.tsv bytes, best + last tensors, eval log records minus wall time)', good and not bad_,
              f'{len(jobs)} arms; differ: {bad_}' + ('' if good else ra.stderr[-1500:] + rb.stderr[-1500:]))
else: print('SKIP reference comparison (PEPO_REF not set)', flush=True)
print('WF8B TEST', 'PASS' if ok else 'FAIL', flush=True); sys.exit(0 if ok else 1)
