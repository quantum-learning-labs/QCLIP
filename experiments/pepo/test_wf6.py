"""wf6 tests for pepo.py: the M4b arms T2N2 (object-vs-piece negative) and T2NR (same-photo noun replacement), and that every existing arm is unchanged.
Tiny synthetic data (g = 3 cells, 60 photos), CPU.
Run: DEV=cpu COMB_SRC=<dir with joint.py> [PEPO_REF=<pepo.py md5 bf7cfe04>] python test_wf6.py <new workdir>     (exit 1 on failure)
With PEPO_REF, existing arms are trained end to end by the reference and by this pepo.py and must give identical steps.tsv and final tensors."""
import os, sys, math, random, subprocess, importlib.util, torch, torch.nn.functional as F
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

# ---- 1. parse_arm: new arms, refusals, old arms unchanged
o2, oR = P.parse_arm('T2N2'), P.parse_arm('T2NR')
check('parse T2N2 / T2NR', o2['neg'] == 'N2' and oR['neg'] == 'NR' and o2['D'] == 2 and o2['fam'] == 'T' and not (o2['grp'] or o2['perm'] or o2['cnorm'] or o2['filt'] or o2['geo']))
for bad in ('T1N2', 'P2N2', 'P2NR', 'T2N2G', 'T2NRc', 'T2N2S', 'T2GN2', 'T2N1', 'T2Q', 'T2NRN2', 'T2N2PS'):
    check(f'refuse {bad}', refuses(P.parse_arm, bad))
OLD = ['T2', 'T1', 'T2G', 'T2F', 'T2F1', 'T2N', 'T2PS', 'T2X', 'T2c', 'T2S', 'T1g', 'P2', 'P1', 'P2G', 'P2F', 'P2N', 'P2X', 'P2c', 'P2S', 'P1g', 'JC', 'JCn', 'JCC', 'JCCn', 'JCCtn', 'JCt', 'JCtn']
R = None
if REF:
    spec = importlib.util.spec_from_file_location('pepo_ref', REF); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    check('reference parse_arm == new parse_arm on all old arms', all(R.parse_arm(a) == P.parse_arm(a) for a in OLD))
    for bad in ('T2N1', 'T2Q', 'T1N2', 'T2N2G'): check(f'reference also refuses {bad}', refuses(R.parse_arm, bad))

# ---- tiny data
N, ntr, g, nn_, nt = 60, 50, 3, 50, 40; Pn = g * g; G = torch.Generator().manual_seed(0)
tc = torch.cat([torch.randint(0, nn_, (300, 2), generator=G), torch.randint(1, nt, (300, 4), generator=G)], 1)
tv = torch.cat([torch.randint(0, nn_, (300, 2), generator=G), torch.randint(1, nt, (300, 4), generator=G)], 1)
fc = [random.Random(i).sample(range(300), 4) for i in range(N)]; fv = [random.Random(1000 + i).sample(range(300), 3) for i in range(N)]
V = torch.ones(N, 36, dtype=torch.bool); X = torch.randn(N, Pn, 256, generator=G)
X = torch.cat([F.normalize(X[..., :128], dim=-1), F.normalize(X[..., 128:], dim=-1)], -1).half()
NE = len(P.edges(g)[1]); devm = torch.zeros(N, dtype=torch.bool); devm[[0, 3, 7, 11, 19, 52, 55]] = True
y = torch.rand(N, NE, generator=G).half(); w = (torch.rand(N, NE, generator=G) > .2).half(); w[devm] = 0
comb, cells, grpf, keepf, pcf = f'{W}/comb_t.pt', f'{W}/cells_t.pt', f'{W}/edges_t.pt', f'{W}/keep_t.pt', f'{W}/pieces_t.pt'
torch.save(dict(V=V, ntr=ntr, fc=fc, tc=tc, fv=fv, tv=tv, nn=nn_, nt=nt), comb); torch.save(dict(X=X), cells); torch.save(dict(y=y, w=w), grpf); torch.save(dict(dev=devm, keep=~devm), keepf)
# synthetic piece table: for non-dev rows, the first two facts get an object segment (2-6 cells) split by n2pieces.split_cells(g = 3); one fact gets 2 instances
pr, pt, pp, gen = [], [], [], random.Random(7)
for i in range(N):
    if devm[i]: continue
    for f in fv[i][:2]:
        for _ in range(2 if f == fv[i][0] and i % 5 == 0 else 1):
            C = gen.sample(range(Pn), gen.randint(2, 6)); a, b = NP.split_cells(C, g); pc = torch.zeros(2, Pn, dtype=torch.bool); pc[0, a] = True; pc[1, b] = True
            pr.append(i); pt.append(f); pp.append(pc)
PT = dict(row=torch.tensor(pr, dtype=torch.int32), tid=torch.tensor(pt, dtype=torch.int32), piece=torch.stack(pp)); torch.save(PT, pcf)

# ---- 2. split_cells (n2pieces): strict, disjoint, covering, on the 8 x 8 grid and g = 3
okc = True; gr = random.Random(1)
for _ in range(2000):
    gg = gr.choice((3, 8)); C = gr.sample(range(gg * gg), gr.randint(2, min(30, gg * gg))); a, b = NP.split_cells(C, gg)
    okc &= bool(a) and bool(b) and not set(a) & set(b) and set(a) | set(b) == set(C) and len(a) == len(C) // 2
check('split_cells: two non-empty disjoint strict pieces covering the segment', okc)
check('split_cells: left / right halves of a row of cells', NP.split_cells([10, 11, 12, 13], 8) == ([10, 11], [12, 13]))
check('split_cells: top / bottom halves of a column', NP.split_cells([2, 10, 18], 8) == ([2], [10, 18]))
check('split_cells refuses one cell', refuses(NP.split_cells, [5], 8))

# ---- 3. own_score with the object mask
torch.manual_seed(3); M = P.PEPO(nn_, nt, 'T2N2', g=g, KG=8).eval(); z = P.cell_z(X[:6].float(), g); n, p = tv[:6, :2], tv[:6, 2:]
with torch.no_grad():
    S, ax = M.score(z, n, p, aux=True); s0 = M.own_score(ax, n, p); s1 = M.own_score(ax, n, p, torch.ones(6, Pn, dtype=torch.bool))
    check('own_score: all-True mask == no mask (exact)', torch.equal(s0, s1))
    check('own_score(no mask) == score diagonal', torch.allclose(s0, S.diagonal(), atol=1e-5), f'{(s0 - S.diagonal()).abs().max():.2e}')
    om = torch.zeros(6, Pn, dtype=torch.bool); om[:, [1, 4, 5]] = True; om[0] = False; om[0, 8] = True
    sm = M.own_score(ax, n, p, om)
    q1, q2, al, be, Rm, _ = M.text(n, p); f1 = torch.einsum('bmd,bd->bm', ax['h'], q1) + ax['g']; f2 = torch.einsum('bmd,bd->bm', ax['h'], q2) + ax['g']
    Kd = P.dense_K(ax['lat']['Kh'], g).double(); u = P.make_u(al, be, Rm).double(); C = torch.einsum('bmnxy,bxy->bmn', Kd, u)
    bf = []
    for b in range(6):
        t_ = sum(math.exp(f1[b, m] + f2[b, k]) * C[b, m, k] for m in range(Pn) for k in range(Pn) if m != k and om[b, k])
        bf.append(math.log(t_) - math.log(Pn * (Pn - 1)))
    check('own_score(mask) == brute force sum over p1 != p2, p2 in the piece, same normaliser', torch.allclose(sm.double(), torch.tensor(bf, dtype=torch.float64), atol=1e-4), f'{(sm.double() - torch.tensor(bf)).abs().max():.2e}')
    check('masked score < full score (a strict piece drops attachment mass)', bool((sm < s0).all()))
    check('own_score refuses an empty mask', refuses(M.own_score, ax, n, p, torch.zeros(6, Pn, dtype=torch.bool)))
# gradient of the N2 term: lowers the object evidence on the piece, raises it on the rest of the photo (P3 / review_math 4.4 sign)
M.zero_grad(); f2v = torch.zeros(Pn, requires_grad=True)
S, ax = M.score(z[:1], n[:1], p[:1], aux=True)
def own_f2(ax, n, p, omask, shift):
    q1, q2, al, be, Rm, _ = M.text(n, p); f1 = torch.einsum('bmd,bd->bm', ax['h'], q1) + ax['g']; f2 = torch.einsum('bmd,bd->bm', ax['h'], q2) + ax['g'] + shift
    f2 = f2.masked_fill(~omask, -1e4) if omask is not None else f2
    Kf = ax['lat']['Kh'].flatten(2); pi, pj = P.pair_order(g); u = P.make_u(al, be, Rm); Hs, Ho = (Kf * u.flatten(1)[:, None]).sum(-1), (Kf * u.transpose(1, 2).flatten(1)[:, None]).sum(-1)
    return torch.log(((f1[:, pi] + f2[:, pj]).exp() * Hs).sum(-1) + ((f1[:, pj] + f2[:, pi]).exp() * Ho).sum(-1)) - math.log(Pn * (Pn - 1))
omk = torch.zeros(1, Pn, dtype=torch.bool); omk[0, [0, 1]] = True
spos = own_f2(ax, n[:1], p[:1], None, f2v); sneg = own_f2(ax, n[:1], p[:1], omk, f2v); F.softplus(sneg - spos).sum().backward(); gr_ = f2v.grad
check('N2 term gradient: + on piece cells, - on the other cells (descent moves object mass off the piece)', bool((gr_[[0, 1]] > 0).all() and (gr_[2:] < 0).all()), str([round(x, 4) for x in gr_.tolist()]))

# ---- 4. Task: set_pieces, n2_term, NR noun, rng streams
cidx = torch.arange(N); Tv = P.Task(fv, tv, 'mix', V, cidx, ntr, devm); Tc = P.Task(fc, tc, 'cap', V, cidx, ntr, devm)
cov = Tv.set_pieces(PT, Pn); check('set_pieces coverage = 2/3 of sampled facts', abs(cov - 2 / 3) < 1e-9, f'{cov:.4f}')
check('set_pieces keeps both instances', len(Tv.pieces[(5, fv[5][0])]) == 2 and len(Tv.pieces[(6, fv[6][0])]) == 1)
bad = dict(PT, row=PT['row'].clone()); bad['row'][0] = 0; check('set_pieces refuses dev rows', refuses(P.Task(fv, tv, 'mix', V, cidx, ntr, devm).set_pieces, bad, Pn))
check('set_pieces refuses a wrong cell count', refuses(P.Task(fv, tv, 'mix', V, cidx, ntr, devm).set_pieces, PT, 64))
bad = dict(PT, tid=PT['tid'].clone()); bad['tid'][0] = [f for f in range(300) if f not in fv[int(PT['row'][0])]][0]
check('set_pieces refuses a tid that is not a fact of its row', refuses(P.Task(fv, tv, 'mix', V, cidx, ntr, devm).set_pieces, bad, Pn))
ix = Tv.tri[:8]; MT = lambda a: (torch.manual_seed(0), P.build(a, nn_, nt, g, KG=8).to(P.dev))[1]
os.environ['N2_LAMBDA'] = '0'
la = Tv.loss(MT('T2N2'), ix, random.Random(0), X, random.Random(1)); lb = Tv.loss(MT('T2'), ix, random.Random(0), X, random.Random(1)); lc = Tv.loss(MT('T2NR'), ix, random.Random(0), X, random.Random(1))
check('N2_LAMBDA=0: T2N2 loss == T2 loss == T2NR loss (exact)', la.item() == lb.item() == lc.item(), f'{la.item()!r} {lb.item()!r} {lc.item()!r}')
os.environ['N2_LAMBDA'] = '1'
r1, r2, r3 = random.Random(0), random.Random(0), random.Random(0); M2 = MT('T2N2'); MR_ = MT('T2NR')
l2 = Tv.loss(M2, ix, r1, X, random.Random(1)); Tv.loss(MT('T2'), ix, r2, X, random.Random(5)); lr = Tv.loss(MR_, ix, r3, X, random.Random(1))
check('main rng stream same for T2 / T2N2 / T2NR', r1.getstate() == r2.getstate() == r3.getstate())
check('T2N2 / T2NR losses finite and above the T2 loss', torch.isfinite(l2).item() and torch.isfinite(lr).item() and l2.item() > lb.item() and lr.item() > lb.item(), f'{l2.item():.4f} {lr.item():.4f} vs {lb.item():.4f}')
l2.backward(); check('T2N2 backward: finite gradients', all(torch.isfinite(x.grad).all() for x in M2.parameters() if x.grad is not None))
# manual N2 term on the same batch: replay the rng streams
rr, rr2 = random.Random(0), random.Random(1); t = [rr.choice(Tv.f[i]) for i in ix]; q = Tv.tr[torch.tensor(t)]; zz = P.cell_z(X[torch.tensor(ix)].float(), g)
with torch.no_grad():
    M2.eval(); S, ax = M2.score(zz, q[:, :2], q[:, 2:], aux=True); om = torch.ones(8, Pn, dtype=torch.bool); hs = []
    for j, (i, f) in enumerate(zip(ix, t)):
        e = Tv.pieces.get((i, f))
        if e is None: hs.append(False); continue
        k = rr2.randrange(len(e)); om[j] = e[k][rr2.randrange(2)]; hs.append(True)
    hm = torch.tensor(hs); term = (F.softplus(M2.own_score(ax, q[:, :2], q[:, 2:], om) - S.diagonal()) * hm).sum() / 8
    term2 = Tv.n2_term(M2, ax, S.diagonal(), t, q, ix, random.Random(1))
check('n2_term == manual sum over photos with a piece entry / B', torch.allclose(term, term2, atol=1e-6) and 0 < hm.sum() < 8, f'{term.item():.5f} {term2.item():.5f} photos {int(hm.sum())}/8')
os.environ['N2_LAMBDA'] = '2'
with torch.no_grad(): term3 = Tv.n2_term(M2, ax, S.diagonal(), t, q, ix, random.Random(1))
check('N2_LAMBDA scales the term', torch.allclose(term3, 2 * term2, atol=1e-6)); os.environ['N2_LAMBDA'] = '1'
check('caption task: no N2 term (no piece table)', Tc.n2_term(M2, ax, S.diagonal(), t, q, ix, random.Random(1)).item() == 0.)
# NR noun: from the same photo when possible, nearest log frequency, never n1 / n2; skipped when the replaced fact is true
nf = Tv._noun_freq(); okn = True; same_photo = 0
for i in Tv.tri:
    for f in Tv.f[i]:
        n1, n2 = Tv.tr[f][:2].tolist(); m_ = Tv.nr_noun(i, n1, n2, random.Random(i)); cand = {x for g_ in Tv.f[i] for x in Tv.tr[g_][:2].tolist()} - {n1, n2}
        okn &= m_ not in (n1, n2)
        if cand:
            same_photo += 1; lf = lambda x: math.log(nf.get(x, 0) + 1); okn &= m_ in cand and abs(lf(m_) - lf(n2)) == min(abs(lf(x) - lf(n2)) for x in cand)
check('NR noun: same photo, nearest log frequency, not n1 / n2', okn and same_photo > 0, f'{same_photo} facts with a same-photo noun')
i0 = Tv.tri[0]; f0 = fv[i0][0]; n1, n2 = Tv.tr[f0][:2].tolist(); fv1 = [list(x) for x in fv]; fv1[i0] = [f0]; T1_ = P.Task(fv1, tv, 'mix', V, cidx, ntr, devm)
m_ = T1_.nr_noun(i0, n1, n2, random.Random(0)); check('NR noun: corpus fallback when the photo has no other noun', m_ not in (n1, n2) and m_ in T1_._noun_freq())
# a replacement that is a true fact of the photo is not used: photo i gets a fact fb = (n1, n2', rho) of its fact fa = (n1, n2, rho); nr_noun forced to n2'
fv2 = [list(x) for x in fv]; tv2 = tv.clone(); i = Tv.tri[0]; fa, fb = fv2[i][0], fv2[i][2]; n2b = (int(tv2[fa][1]) + 1) % nn_; tv2[fb] = torch.cat([tv2[fa][:1], torch.tensor([n2b]), tv2[fa][2:]])
Tt = P.Task(fv2, tv2, 'mix', V, cidx, ntr, devm); Tt.set_pieces(PT, Pn); Tt.nr_noun = lambda *a_: n2b; qq = tv2[[fa]]
with torch.no_grad():
    M2.eval(); _, ax1 = MR_.score(P.cell_z(X[[i]].float(), g), qq[:, :2], qq[:, 2:], aux=True)
    check('NR set-up: (row, fa) has a piece entry and fb is found by lookup', (i, fa) in Tt.pieces and Tt.lookup(tuple(tv2[fb].tolist())) == fb)
    check('NR: a replacement that is a true fact of the photo is skipped', Tt.n2_term(MR_, ax1, torch.zeros(1), [fa], qq, [i], random.Random(0)).item() == 0.)
    Tt.nr_noun = lambda *a_: (n2b + 1) % nn_
    check('NR: a false replacement is used', Tt.n2_term(MR_, ax1, torch.zeros(1), [fa], qq, [i], random.Random(0)).item() > 0.)

# ---- 5. run(): refusal without N2_PIECES, end to end T2N2 / T2NR, resume identity
base = dict(os.environ, DEV='cpu', STEPS='12', BS='8', CKPT_EVERY='5', KEEP=keepf, COMB_SRC=COMB_SRC, PYTHONUNBUFFERED='1', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '4'), GATHER='index')
for k in ('N2_PIECES', 'N2_LAMBDA', 'GRP', 'MAX_SEC', 'PEPO_TEST_SIGNAL_AFTER'): base.pop(k, None)
r = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/nopieces', 'T2N2:0'], env=base, capture_output=True, text=True)
check('run refuses T2N2 without N2_PIECES', r.returncode != 0 and 'N2_PIECES' in r.stderr)
r = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/n2', 'T2N2:0', 'T2NR:0'], env=dict(base, N2_PIECES=pcf), capture_output=True, text=True)
n2l = [x for x in r.stdout.splitlines() if x.startswith('[N2]')]
check('run T2N2 + T2NR end to end', r.returncode == 0 and 'RUN DONE' in r.stdout, ' | '.join(n2l) + (r.stderr[-2000:] if r.returncode else ''))
import json
recs = [json.loads(x) for x in open(f'{W}/n2/T2N2_s0.log.jsonl')] if os.path.exists(f'{W}/n2/T2N2_s0.log.jsonl') else []
check('T2N2 log carries n2_last_batch', any('n2_last_batch' in x for x in recs), str([x.get('n2_last_batch') for x in recs][:3]))
r = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/n2r', 'T2N2:0', 'T2NR:0'], env=dict(base, N2_PIECES=pcf, PEPO_TEST_SIGNAL_AFTER='7:TERM', STOP_EXIT='3'), capture_output=True, text=True)
r2 = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/n2r', 'T2N2:0', 'T2NR:0'], env=dict(base, N2_PIECES=pcf), capture_output=True, text=True)
same = r.returncode == 3 and r2.returncode == 0
for a in ('T2N2', 'T2NR'):
    same &= P.read_steps(f'{W}/n2/{a}_s0.steps.tsv') == P.read_steps(f'{W}/n2r/{a}_s0.steps.tsv')
    A_, B_ = torch.load(f'{W}/n2/{a}_s0_last.pt', weights_only=False)['model'], torch.load(f'{W}/n2r/{a}_s0_last.pt', weights_only=False)['model']; same &= all(torch.equal(A_[k], B_[k]) for k in A_)
check('T2N2 / T2NR: stop by SIGTERM at step 7 + resume == uninterrupted (exact, GATHER=index)', same, f'rc {r.returncode} {r2.returncode}' + (r2.stderr[-1500:] if r2.returncode else ''))

# ---- 6. existing arms bit-identical to the reference pepo.py (end to end, real optimiser, both GATHER modes)
if R is not None:
    jobs = ['T2:0', 'T2N:0', 'T2PS:0', 'T2X:0', 'T2G:0', 'T2c:0', 'T2S:0', 'T1:0', 'T1g:0'] + (['JCn:0', 'JCtn:0', 'JCCtn:0'] if os.path.exists(os.path.join(COMB_SRC, 'joint.py')) else [])
    for gat in ('select', 'index'):
        e = dict(base, GRP=grpf, GATHER=gat, N2_PIECES=pcf)
        ra = subprocess.run([sys.executable, REF, 'run', comb, cells, f'{W}/ref_{gat}'] + jobs, env=e, capture_output=True, text=True)
        rb = subprocess.run([sys.executable, PEPO, 'run', comb, cells, f'{W}/new_{gat}'] + jobs, env=e, capture_output=True, text=True)
        good, bad_ = ra.returncode == 0 and rb.returncode == 0, []
        for j in jobs:
            a = j.split(':')[0]
            if not good: break
            st_ok = open(f'{W}/ref_{gat}/{a}_s0.steps.tsv').read() == open(f'{W}/new_{gat}/{a}_s0.steps.tsv').read()
            mt_ok = all(all(torch.equal(x[k], y[k]) for k in x) for x, y in ((torch.load(f'{W}/ref_{gat}/{a}_s0{s}.pt', weights_only=False)['model'], torch.load(f'{W}/new_{gat}/{a}_s0{s}.pt', weights_only=False)['model']) for s in ('', '_last')))
            if not (st_ok and mt_ok): bad_.append(a)
        check(f'existing arms bit-identical to the reference (GATHER={gat}: steps.tsv bytes, best + last tensors)', good and not bad_, f'{len(jobs)} arms; differ: {bad_}' + ('' if good else ra.stderr[-1500:] + rb.stderr[-1500:]))
else: print('SKIP reference comparison (PEPO_REF not set)', flush=True)
print('WF6 TEST', 'PASS' if ok else 'FAIL', flush=True); sys.exit(0 if ok else 1)
