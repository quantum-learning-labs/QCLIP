"""Checks for --grid both (C64) and --proper fail (F) before training.     test_both.py   (from the worktree, on a GPU node)
 1 old code = new code: same losses over training steps (bit-identical), and one stored run of every family scores bit-identically
 2 F: words sum to 1, 0 < z <= 1, the two role orders sum to 1, L >= largest eigenvalue, loglik = brute-force sum over pointings, finite gradients
 3 both: the two site sources hold the same boxes in the same order (evaluation photos and the bank), blocks of unit length, finite gradients"""
import sys, os, subprocess, types, itertools, collections, pickle, re, torch, torch.nn.functional as F
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.argv = ['board.py', 'none']; ORIGINAL = '6ac43fb'      # last commit before --grid both / --proper


def original(name):
    """module `name` as committed in ORIGINAL"""
    m = types.ModuleType(name); m.__file__ = f'{HERE}/{name}.py'; sys.modules[name] = m
    exec(compile(subprocess.check_output(['git', 'show', f'{ORIGINAL}:experiments/gg/{name}.py'], text=True), f'{name}@{ORIGINAL}', 'exec'), m.__dict__); return m


G0, B0 = original('gg'), original('board'); del sys.modules['gg'], sys.modules['board']
import gg as G, board as B
assert B0.G is G0 and B.G is G and G is not G0
dev = 'cuda'; D = G.D; FAILED = []
def check(name, ok, info=''): print('ok    ' if ok else 'FAILED', name, info, flush=True); FAILED.extend([] if ok else [name])
def finite_grads(m): g = [p.grad for p in m.parameters() if p.grad is not None]; return len(g) > 5 and all(x.isfinite().all() for x in g) and any(x.abs().sum() > 0 for x in g)

# real captions on real evaluation photos
st = pickle.load(open(G.ST, 'rb')); V = B.vocab(st); mm = B.imgmap('img_coco_val2017.pt'); df = pickle.load(open(D + 'mscoco/processed/validation.pkl', 'rb'))
cap, img = zip(*[(s, mm[int(i)]) for i, ss in zip(df['image_id'][:400], st['coco5k']) for s in ss]); C, img = G.encode_all(cap, V), torch.tensor(img)
SITES = {'': G.load_sites('eval'), 'win': G.load_sites('eval', 'win'), 'crop': G.load_sites('eval', 'crop'), 'both': G.load_sites('eval', 'both')}; SITES['det'] = SITES['win']
def ll(m, S, j): u, inv = torch.unique(img[j], return_inverse=True); return m.loglik(m.image_state(S, u, dev), [c[j].to(dev) for c in C], inv.to(dev))

# 1 ------------------------------------------------------------------------------------------------------------- old = new
torch.use_deterministic_algorithms(True, warn_only=True)
def losses(mod, grid, steps=12):
    torch.manual_seed(0); m = mod.GG(V, 'gg', d=64, geo=True, grid=grid).to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4); out = []
    for i in range(steps): l = -ll(m, SITES[grid], torch.arange(i * 150, i * 150 + 150)).mean(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.); opt.step(); out.append(l.item())
    return out
for g in ('', 'det'): a, b = losses(G0, g), losses(G, g); check(f'training losses, grid "{g}"', a == b, f'{a[0]:.6f} -> {a[-1]:.6f} | {b[0]:.6f} -> {b[-1]:.6f}')
torch.use_deterministic_algorithms(False); fam = {}
for r in sorted(os.listdir(B.R)):
    if os.path.exists(f'{B.R}{r}/best.pt') and not r.startswith(('smoke', 'c64', 'pf')): fam.setdefault(re.sub(r'_s\d+$', '', r), r)
with torch.no_grad():
    for r in fam.values():
        try: m0 = B0.load(r, V)
        except Exception as e: print('skipped', r, '(the original code cannot load it either)', type(e).__name__); continue
        m1 = B.load(r, V); j = torch.arange(100 if m0.grid == 'win' or m0.arm == 'ctx' else 500); a, b = ll(m0, SITES[m0.grid], j), ll(m1, SITES[m1.grid], j); check(f'stored run {r}', torch.equal(a, b), f'{a.mean():.4f}'); del m0, m1
    I, p, n, _, _ = B.items(st)['aro_att']; I = torch.tensor(I)
    for r in ('g2_e30d64_s0', 'gd_e30d64_s0'):
        m = B.load(r, V); q = torch.load(f'{B.OUT}text2_{r}.pt', weights_only=False)['aro_att']['true']; x, y = (B.ll(m, SITES[m.grid], G.encode_all(z, V), I, 128 if m.grid else 512) for z in (p, n)); check(f'ARO-Att margins of {r} against the stored file', (x - y - q).abs().max() < 1e-3, f'largest difference {(x - y - q).abs().max():.1e}, equal {torch.equal(x - y, q)}')

# 2 ------------------------------------------------------------------------------------------------------------- proper heads
def brute(m, S, s, i):
    """log p(caption s | photo i) from the measurement operators themselves, in double precision, summed over all pointings"""
    stt = m.image_state(S, torch.tensor([i]), dev); phi, chi = stt['phi'][0].double(), stt['chi'][0].double(); pi = stt['logpi'][0].double().exp(); val = stt['valid'][0]; I_ = torch.eye(m.d, device=dev, dtype=torch.double); T = {}
    for h in 'nmt':
        E = F.normalize(getattr(m, f'E_{h}').double(), dim=-1); p0 = getattr(m, f'lp0_{h}').double().exp(); M = (p0 * getattr(m, f'b_{h}').double().exp())[:, None, None] * (m.lam * I_ + (1 - m.lam) * m.d * E[:, :, None] * E[:, None])
        L = m.head_operator(h)[1].double().exp(); eff = M / L + p0[:, None, None] * (I_ - M.sum(0) / L); check('effects sum to the identity, head ' + h, (eff.sum(0) - I_).abs().max() < 1e-6) if s is caps[0] else None      # F_w = M_w / L + p0(w) (1 - S / L)
        T[h] = torch.einsum('jd,wde,je->jw', phi, eff, phi); T[h][0] = p0 if h != 't' else T[h][0]
    n, md, fr, tok, _ = [c[0].to(dev) for c in G.encode_all([s], V2)]; tot = 0.
    e = m.eta(chi[None].float(), tok[None])[0].double(); sg = torch.sigmoid
    for pt in itertools.product([j for j in range(len(val)) if val[j]], repeat=len(s['nouns'])):
        p = 1.
        for k, j in enumerate(pt): p = p * pi[j] * T['n'][j, n[k]] * torch.stack([T['m'][j, w] for w in md[k] if w >= 0] + [torch.ones_like(p0[0])]).prod()
        for f, (a, _, c) in enumerate(s['frames']): p = p * torch.stack([(T['t'][pt[a], t] + T['t'][pt[c], t]) / 2 for t in tok[f] if t >= 0]).prod() * (sg(e[f, pt[a]]) + sg(-e[f, pt[c]])) / 2
        tot = tot + p
    return tot.log().item()
V2 = {k: G.Vocab(collections.Counter({w: 10 - i for i, w in enumerate(ws)}), 100) for k, ws in dict(n=['man', 'horse', 'dog', 'hat', 'field'], m=['red', 'big', 'old'], t=['ride', 'on', 'near', 'wear']).items()}
caps = [dict(nouns=['man', 'horse', 'hat'], mods=[['old'], ['big', 'red'], []], frames=[(0, 'ride on', 1), (0, 'wear', 2)]), dict(nouns=['dog', 'field'], mods=[[], []], frames=[(1, 'on', 0)]), dict(nouns=['man'], mods=[['red']], frames=[])]
torch.manual_seed(1); m = G.GG(V2, 'gg', d=8, geo=True, grid='det', proper='fail').to(dev)
with torch.no_grad():
    for p, s in ((m.A, .5), (m.sg, 1.), (m.b_n, .7), (m.b_m, .7), (m.b_t, .7)): p.normal_(0, s)
    S = dict(feat=torch.randn(3, G.NOBJ, 128).half(), geom=torch.rand(3, G.NOBJ, 6), mask=torch.zeros(3, G.NOBJ, dtype=torch.bool), glob=torch.randn(3, 128).half()); S['mask'][:, :3] = True
    full = m.loglik(m.image_state(S, torch.arange(3), dev), [c.to(dev) for c in G.encode_all(caps, V2)], torch.arange(3, device=dev)).tolist(); bf = [brute(m, S, s, i) for i, s in enumerate(caps)]; check('loglik = brute force over pointings', max(abs(a - b) for a, b in zip(full, bf)) < 1e-4, f'{full} {bf}')

m = G.GG(V, 'gg', d=64, geo=True, grid='det', proper='fail').to(dev); trained = B.load('gd_e30d64_s0', V)
def proper_checks(m, name):
    with torch.no_grad():
        s = m.image_state(SITES['det'], img.unique()[:128], dev); T = m.tables(s['phi']); check(f'{name}: words sum to 1', (w := max((T[h].exp().sum(-1) - 1).abs().max().item() for h in 'nmt')) < 1e-5, f'{w:.1e}'); z = {h: m.fail_logp(s['phi'], h)[1] for h in 'nmt'}; check(f'{name}: z in (0, 1]', all(0 < v.min() and v.max() <= 1 for v in z.values()), str({h: (round(v.min().item(), 4), round(v.max().item(), 4)) for h, v in z.items()}))
        for h in 'nmt': S_, l = m.head_operator(h); top = torch.linalg.eigvalsh(S_.double().cpu())[-1].item(); check(f'{name}: L >= largest eigenvalue, head {h}', 1 <= l.exp().item() / top < 64 ** (1 / 512) + 1e-4, f'L / eigenvalue {l.exp().item() / top:.4f}'); q = torch.einsum('...d,de,...e->...', s['phi'], S_, s['phi']) / l.exp(); check(f'{name}: z = <phi|S|phi> / L, head {h}', (q - z[h]).abs().max() < 1e-5)
        two = [dict(nouns=['man', 'horse'], mods=[[], []], frames=[(a, p, 1 - a)]) for p in ('ride', 'on') for a in (0, 1)]; cc = [c.to(dev) for c in G.encode_all(two, V)]; e = m.eta(s['chi'][:1], cc[3][:1])[0, 0]; ro = torch.logaddexp(F.logsigmoid(e)[:, None], F.logsigmoid(-e)[None]).exp() / 2; check(f'{name}: role orders sum to 1', (ro + ro.t() - 1).abs().max() < 1e-5, f'largest |rho - 1/2| {(ro - .5).abs().max():.3f}')
        io = torch.zeros(4, dtype=torch.long, device=dev); M = len(e); x = torch.full((4, G.K + 1, M), G.NEG, device=dev); x[:2, 0, 2] = x[:2, 1, 3] = x[2:, 0, 2] = x[2:, 1, 3] = 0.; s1 = {k: v[:1] for k, v in s.items()}
        lp = m.loglik(s1, cc, io, extra=x); no = m.loglik(dict(s1, chi=torch.zeros_like(s1['chi'])), cc, io, extra=x)     # empty role state: rho = 1/2 in both orders
        check(f'{name}: the two orders of a fixed pointing sum to 1 inside loglik', ((lp - no).exp() / 2).view(2, 2).sum(1).sub(1).abs().max() < 1e-4)
    m.zero_grad(); (-ll(m, SITES['det'], torch.arange(400)).mean()).backward(); check(f'{name}: finite gradients', finite_grads(m))
proper_checks(m, 'F at start'); m.load_state_dict(trained.state_dict()); proper_checks(m, 'F with the weights of GD')
with torch.no_grad(): j = torch.arange(len(img)).split(500); a, b = (torch.cat([ll(x, SITES['det'], k) for k in j]).mean().item() for x in (trained, m)); print(f'GD {a:.3f} nats, the same weights read as F {b:.3f} ({b - a:+.2f}; design note, own code: -3.97)')

# 3 ------------------------------------------------------------------------------------------------------------- both feature sets
S = SITES['both']; check('grid tensor not kept', 'grid' not in S); w = S['mask'].nonzero()[:40000]; x, y = (S[k][w[:, 0], w[:, 1]].float() for k in ('feat32', 'feat')); x, y = F.normalize(x, dim=-1), F.normalize(y, dim=-1); h = len(w) // 2
A = torch.linalg.solve(x[:h].double().T @ x[:h].double() + 1e-2 * torch.eye(512, dtype=torch.double), x[:h].double().T @ y[:h].double()).float(); pr = F.normalize(x[h:] @ A, dim=-1) @ F.normalize(y[h:], dim=-1).T
own = w[h:, 0]; pr = pr.masked_fill(own[:, None] != own[None], -9); hit = (pr.argmax(1) == torch.arange(len(pr))).float().mean().item(); ch = (own[:, None] == own[None]).sum(1).float().reciprocal().mean().item()
check('a box is found again among the boxes of its photo from the other feature set (order test)', hit > 3 * ch, f'{hit:.3f}, chance {ch:.3f}')
torch.manual_seed(0); m = G.GG(V, 'gg', d=64, geo=True, grid='both').to(dev); check('encoder and saliency read 512 + 128 + 6 numbers', m.enc.in_features == m.sal.in_features == 646, f'{sum(p.numel() for p in m.parameters())} parameters'); seen = []
k = m.sal.register_forward_hook(lambda _, i, o: seen.append(i[0])); (-ll(m, S, torch.arange(400)).mean()).backward(); k.remove(); check('C64: finite gradients', finite_grads(m)); q = seen[0][:, 0]; check('blocks have unit length', max((q[:, :512].norm(dim=-1) - 1).abs().max(), (q[:, 512:640].norm(dim=-1) - 1).abs().max()) < 1e-3)
B.Sev, B.B = SITES[''], torch.load(B.OUT + 'bank.pt', weights_only=False); Se, Bk = B.site_sets(m); check('board: bank of 2,000 photos merged', len(Bk['mask']) == 2000 and Bk['feat32'].shape[-1] == 512 and Bk['feat'].shape[-1] == 128); check('board: cross() runs', B.cross(m, Bk, torch.arange(40), [c[:200] for c in C]).isfinite().all())
print('ALL OK' if not FAILED else f'FAILED: {FAILED}'); print('peak memory %.1f GB' % (torch.cuda.max_memory_allocated() / 1e9)); print('TEST_BOTH DONE')
