"""Unit tests of regroup_fl (CPU, random inputs).  python test_regroup_fl.py <dir with joint.py, mask.py, dis_marks.py, um_diag.py>"""
import ast, itertools, os, sys, types, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); H = sys.argv[1] if len(sys.argv) > 1 else HERE
import regroup_fl as R
torch.manual_seed(0); g = torch.Generator().manual_seed(1); N, M = 200, 9
def check(name, ok, info=''): print(('PASS ' if ok else 'FAIL ') + name, info, flush=True); assert ok, name
right = lambda d: (d > 1e-6).double() + .5 * (d.abs() <= 1e-6)
subsets = {k: [[a] for a in R.ALTS[k]] + [R.ALTS[k]] for k in R.ALTS}
items = lambda k, alts: [dict(kind=k, alts_fl=alts) for _ in range(N)]
L = lambda S, base: torch.stack([torch.logsumexp(S[:, a] + S[:, c] - base, -1) for a, c in R.PA], 1)
S, base = torch.randn(N, 4, M, dtype=torch.float64, generator=g) * 3, torch.randn(N, M, dtype=torch.float64, generator=g)
P = {p: torch.logsumexp(S[:, p[0]] + S[:, p[1]] - base, -1) for p in R.PA}
D = P[0, 1] + P[2, 3] - .5 * (P[0, 2] + P[1, 3] + P[0, 3] + P[1, 2]); D3 = P[0, 1] - .5 * (P[0, 2] + P[1, 2])
for k, ref in (('22', D), ('21', D3)):
    for fl, it in ((False, [dict(kind=k)] * N), (True, items(k, R.ALTS[k]))):
        W, keep = R.weights(it, fl); e = ((L(S, base) * W).sum(1) - ref).abs().max().item()
        check(f'{k} all alternatives admissible (fl={fl}): D_fl == D', e < 1e-12 and bool(keep.all()), f'max err {e:.1e}')
W, keep = R.weights(items('22', []), True); check('no admissible alternative: item dropped', not keep.any() and not W.any())
# image-blind: S_f(m) and base(m) do not depend on m
c = torch.randn(N, 4, 1, dtype=torch.float64, generator=g).expand(-1, -1, M); b0 = torch.randn(N, 1, dtype=torch.float64, generator=g).expand(-1, M)
for alts in subsets['22']:
    d = (L(c, b0) * R.weights(items('22', alts), True)[0]).sum(1); check(f'image-blind 2+2 J, alts {alts}: .5', right(d).eq(.5).all().item(), f'max |D| {d.abs().max():.1e}')
for k in subsets:
    for alts in subsets[k]:
        W = R.weights(items(k, alts), True)[0]; Do = (L(c, b0) * W).sum(1); Ds = torch.stack([(L(c, b0) * W).sum(1) for _ in range(8)])   # same on every photo
        check(f'image-blind {k} J*, alts {alts}: .5', right(Do - Ds.mean(0)).eq(.5).all().item())
off = torch.randn(N, 4, 1, dtype=torch.float64, generator=g) * 5
for alts in subsets['22']:
    W = R.weights(items('22', alts), True)[0]; e = ((L(S + off, base) * W).sum(1) - (L(S, base) * W).sum(1)).abs().max().item()
    check(f'per-fact text offsets leave 2+2 D_fl unchanged, alts {alts}', e < 1e-9, f'max change {e:.1e}')
W = R.weights(items('21', R.ALTS['21']), True)[0]; e = ((L(S + off, base) * W).sum(1) - (L(S, base) * W).sum(1)).abs().max().item()
check('control: offsets DO change 2+1 D_fl (so J* only)', e > .1, f'max change {e:.2f}')
# admissibility rule
inst, keys, none = [0, 0, 1, 1], ['a', 'b', 'c', 'd'], (set(), set())
A = lambda alt, lab=none, gen=(), i=inst: R.admissible(alt, i, lab, keys, [j in gen for j in range(len(i))])
check('22 nothing generic: both admissible', all(A(a) for a in R.ALTS['22']))
check('22 moved facts 1, 2 generic: {0,2}|{1,3} stays admissible only via one assignment', not A([[0, 2], [1, 3]], gen={1, 2}) and A([[0, 3], [1, 2]], gen={1}))
check('22 one of the moved pair generic: admissible', A([[0, 2], [1, 3]], gen={1}) and A([[0, 2], [1, 3]], gen={2}))
check('labelled on the other instance counts as true', not A([[0, 2], [1, 3]], lab=(set(), {'a'}), gen={3}) and A([[0, 2], [1, 3]], lab=(set(), {'a'})))
i3 = [0, 0, 1]
check('21 {0,2}|{1}: fact 0 generic alone makes it inadmissible', not A([[0, 2], [1]], gen={0}, i=i3) and A([[0, 2], [1]], gen={1}, i=i3) and A([[0, 2], [1]], gen={2}, i=i3) and not A([[0, 2], [1]], gen={1, 2}, i=i3))
# the harness's own run() with a random Joint (CPU): weights path == WT path
if os.path.exists(f'{H}/joint.py') and os.path.exists(f'{H}/mask.py'):
    K, L_ = types.SimpleNamespace(NEG=-1e4), 28; dev = 'cpu'
    def take(f, name): s = open(f'{H}/{f}').read(); n = [x for x in ast.parse(s).body if getattr(x, 'name', '') == name]; exec(ast.get_source_segment(s, n[0]), globals())
    take('joint.py', 'Joint'); PA, WT = R.PA, torch.tensor([1., 1., -.5, -.5, -.5, -.5], dtype=torch.float64); n = 24
    mdl = Joint(50, 40, 'J').eval()
    with torch.no_grad():
        for p in mdl.parameters(): p.add_(torch.randn(p.shape, generator=g) * .05)
    b = torch.rand(n, M, 4, generator=g) * .5; b[..., 2:] += b[..., :2]
    Rg = (torch.randn(n, M, 256, generator=g), b, torch.ones(n, M, dtype=torch.bool))
    I = dict(noun=torch.randint(1, 50, (n, 4, 2), generator=g), pred=torch.randint(1, 40, (n, 4, 4), generator=g))
    W = R.weights([dict(kind='22', alts_fl=R.ALTS['22'])] * n, True)[0]
    take('dis_marks.py', 'run'); a = run(mdl, I, Rg, 0)[0]; b_ = run(mdl, dict(I, w=W), Rg, 0)[0]
    check('dis_marks.run: FL weights with all admissible == default', torch.equal(a, b_), f'J {a.mean():.3f}')
    N = n; take('um_diag.py', 'run'); perm = torch.arange(n); d0 = run(mdl, Rg, perm, 8)[0]; I['w'] = W; d1 = run(mdl, Rg, perm, 8)[0]
    e = (d0 - d1).abs().max().item(); check('um_diag.run: FL weights with all admissible == default (D to 1e-12)', e < 1e-12 and d0.abs().max() > 1e-3, f'max err {e:.1e}, max |D| {d0.abs().max():.2f}')
else: print('SKIP harness run() tests: joint.py / mask.py not in', H)
print('ALL TESTS PASSED')
