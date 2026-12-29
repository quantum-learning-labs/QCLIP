"""Pair term from facts without region labels (reports/2026-12-29_weak_pair.md).  weak.py <regs dir (unused)> <supervised joint dir> prep | run <1|2> <arm:seed>... | marks"""
import os, sys, json, pickle, collections, random, time, shutil, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); E = os.path.abspath(HERE + '/../../..'); A = sys.argv[:]
import joint as Jn; import ptr; from ptr import K, dev, L; import gg as G
S0 = E + '/out/enc/sam/'; DATA = os.path.join(S0, os.environ.get('WEAK', 'weak.pt')); MR = 24
def iou(a, b): w = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return w / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w)
def prep():
    D = ptr.data(); st = pickle.load(open(G.ST, 'rb')); cn, ct = collections.Counter(), collections.Counter(); d0 = torch.load(Jn.DATA, mmap=True)
    for ss in st['train']:
        for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
    Vn, Vt = G.Vocab(cn, 3000), G.Vocab(ct, 2000); LM = json.load(open('out/gg/lemmas.json')); assert (len(Vn), len(Vt)) == (d0['nn'], d0['nt'])
    N = lambda w: Vn(w if Vn(w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w); nm = lambda o: (o.get('name') or (o.get('names') or [''])[0]).lower().strip()
    def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.split() if w not in ('the', 'a', 'an')][:4]; return tuple(t + [-1] * (4 - len(t)))
    imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; meta = {int(r['image_id']): r for r in json.load(open('data/vg/raw/image_data.json'))}; use = {r: 0 for r in D['train']}; use.update({r: 1 for r in D['held']}); P, tid = {}, {}
    for im in json.load(open('data/vg/raw/relationships.json')):
        m = meta[int(im['image_id'])]; r_ = imtr.get(int(m['coco_id'])) if m.get('coco_id') else None
        if r_ not in use or r_ in P: continue
        node, fact = [], []
        def idx(o):
            n, b = nm(o), (o['x'], o['y'], o['x'] + o['w'], o['y'] + o['h'])
            for k, (q, c) in enumerate(node):
                if q == n and iou(b, c) > .5: return k
            node.append((n, b)); return len(node) - 1
        for r in im['relationships']:
            a, b = idx(r['subject']), idx(r['object']); n1, n2, t = N(nm(r['subject'])), N(nm(r['object'])), tok(r['predicate'].lower().strip())
            if a != b and n1 and n2 and max(t) > 0 and max(a, b) < MR: fact.append((a, b, tid.setdefault((n1, n2, *t), len(tid))))
        if fact: P[r_] = ([[b[0] / m['width'], b[1] / m['height'], b[2] / m['width'], b[3] / m['height']] for _, b in node[:MR]], sorted(set(fact)))
    rows = sorted(P, key=lambda r: (use[r], r)); n = len(rows); B, V = torch.zeros(n, MR, 4), torch.zeros(n, MR, dtype=torch.bool)
    for i, r in enumerate(rows): b = torch.tensor(P[r][0]); B[i, :len(b)], V[i, :len(b)] = b.clamp(0, 1), True
    ph, X = ptr.K.Photos(D['det']), []
    for j in torch.arange(n).split(128):
        raw = ph.load(torch.tensor([rows[k] for k in j.tolist()]))[0].to(dev).float(); b = B[j].to(dev); a, h = K.profile(b[..., 1] * L, b[..., 3] * L, L), K.profile(b[..., 0] * L, b[..., 2] * L, L); w = (a[..., None] * h[..., None, :]).flatten(2) + 1e-6; X.append(F.normalize(torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), raw), dim=-1).flatten(2).half().cpu())
    f1 = [[f[2] for f in P[r][1]] for r in rows]; f2 = []       # triple ids; pairs of facts with the same subject region and different objects
    for r in rows: q = P[r][1]; f2.append([(x[2], y[2]) for k, x in enumerate(q) for y in q[k + 1:] if x[0] == y[0] and x[1] != y[1] and x[2] != y[2]])
    K.save(dict(rows=torch.tensor(rows), X=torch.cat(X), B=B, V=V, f1=f1, f2=f2, triple=torch.tensor(list(tid)), ntr=sum(use[r] == 0 for r in rows), nn=len(Vn), nt=len(Vt)), DATA); print('PREP DONE photos', n, 'triples', len(tid), 'facts', sum(map(len, f1)), 'shared-subject pairs', sum(map(len, f2)), 'regions', V.sum(1).float().mean().item())
def cells():
    """the three other cells of the 2 x 2: facts from VG or captions, candidates labelled or automatic"""
    d, o, r = torch.load(DATA), torch.load(S0 + 'weak.pt'), torch.load(Jn.DATA); assert d['f1'] == o['f1'] and torch.equal(d['X'], o['X']); rows = d['rows'].tolist(); st = pickle.load(open(G.ST, 'rb')); imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}
    cn, ct = collections.Counter(), collections.Counter()
    for ss in st['train']:
        for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
    Vn, Vt = G.Vocab(cn, 3000), G.Vocab(ct, 2000); LM = json.load(open('out/gg/lemmas.json')); C = {}
    for f, k in (('train', 'train'), ('val_holdout', 'val')):
        ids = [int(i) for i in pickle.load(open(f'data/mscoco/processed/tn/{f}.pkl', 'rb'))['image_id']]; assert len(ids) == len(st[k]); C.update({imtr[i]: ss for i, ss in zip(ids, st[k]) if i in imtr})
    def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.split() if w not in ('the', 'a', 'an')][:4]; return tuple(t + [-1] * (4 - len(t)))
    tr = d['triple']; vn = [set(tr[f][:, :2].flatten().tolist()) for f in d['f1']]; cap = [{Vn(n) for s in C.get(x, []) for n in s['nouns']} for x in rows]; same, other = [sum(len(cap[(k + sh) % len(rows)] & vn[k]) for k in range(len(rows))) / len(rows) for sh in (0, 1)]; print(f'nouns shared by captions and VG labels: same photo {same:.2f}, next photo {other:.2f}'); assert same > 3 * other
    tid, f1 = {}, []
    for x in rows:
        q = set()
        for s in C.get(x, []):
            for a, p, b in s['frames']:
                n1, n2, t = Vn(s['nouns'][a]), Vn(s['nouns'][b]), tok(p)
                if n1 and n2 and max(t) > 0: q.add(tid.setdefault((n1, n2, *t), len(tid)))
        f1.append(sorted(q))
    print('caption facts per photo', sum(map(len, f1)) / len(f1), 'photos with none', sum(not q for q in f1), 'triples', len(tid)); at = torch.full((int(max(r[k]['row'].max() for k in ('train', 'held', 'test'))) + 1,), -1); [at.__setitem__(r[k]['row'], r[k]['i']) for k in ('train', 'held', 'test')]; i = at[d['rows']]; assert (i >= 0).all(), int((i < 0).sum())
    vg, cp, lab, aut = dict(f1=d['f1'], f2=d['f2'], triple=tr), dict(f1=f1, f2=[[] for _ in f1], triple=torch.tensor(list(tid))), {k: d[k] for k in 'XBV'}, {k: r[k][i] for k in 'XBV'}
    for n, a, b in (('VA', vg, aut), ('CL', cp, lab), ('CA', cp, aut)): K.save(dict(**a, **b, rows=d['rows'], ntr=d['ntr'], nn=d['nn'], nt=d['nt']), f'{S0}weak_{n}.pt')
    print('CELLS DONE')
def score(M, x, b, v, n, p, shared):
    """log mean over assignments [facts, photos]; n [Q, 1|2, 2], p [Q, 1|2, 4]"""
    z = torch.cat([x, (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1); h, g = M.h(z), M.g(z)[..., 0]; ln = v.sum(1).float().log(); T = 0; pg = M.pg(M.pair(b)) if M.arm == 'J' else None; no = ~v
    for k in range(n.shape[1]):
        nk, pk = n[:, k], p[:, k]; m = (pk > 0).float()[..., None]; t = torch.cat([M.Ec(nk[:, 0]), (M.Pc(pk.clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1), M.Ec(nk[:, 1])], -1); e1, e2 = M.q(t).chunk(2, -1)
        f1, f2 = [torch.einsum('bmd,qd->qbm', h, q) + g[None] for q in (M.E(nk[:, 0]) + e1, M.E(nk[:, 1]) + e2)]; f2 = f2.masked_fill(no[None], -1e4)
        if M.arm == 'J': r1, r2 = M.r(t).chunk(2, -1); S = torch.einsum('bmnk,qk->qbmn', pg, r1) + torch.einsum('bmk,qk,bnk->qbmn', M.a(z), r2, M.b(z)); f1 = f1 + torch.logsumexp(S + f2[:, :, None], 3)
        else: f1 = f1 + torch.logsumexp(f2, 2, keepdim=True)
        T = T + f1 - ln[None, :, None]
    if shared: T = T - torch.einsum('bmd,qd->qbm', h, M.E(n[:, 0, 0])) - g[None]
    return torch.logsumexp(T.masked_fill(no[None], -1e4), 2) - ln[None]
def own(M, x, b, v, n, P):
    """log mean over assignments of each photo's own noun pair with every candidate relation: n [B, 2], P [B, K, 4] -> [B, K]"""
    z = torch.cat([x, (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1); h, g = M.h(z), M.g(z)[..., 0]; m = (P > 0).float()[..., None]; B, K_ = P.shape[:2]; e = lambda t: t[:, None].expand(B, K_, -1); t = torch.cat([e(M.Ec(n[:, 0])), (M.Pc(P.clamp(min=0)) * m).sum(2) / m.sum(2).clamp(min=1), e(M.Ec(n[:, 1]))], -1); e1, e2 = M.q(t).chunk(2, -1); no = ~v[:, None]
    f1, f2 = [(torch.einsum('bmd,bkd->bkm', h, e(M.E(n[:, j])) + q) + g[:, None]).masked_fill(no, -1e4) for j, q in ((0, e1), (1, e2))]
    if M.arm != 'J': return torch.logsumexp(f1, 2) + torch.logsumexp(f2, 2)
    r1, r2 = M.r(t).chunk(2, -1); S = torch.einsum('bmnd,bkd->bkmn', M.pg(M.pair(b)), r1) + torch.einsum('bmd,bkd,bnd->bkmn', M.a(z), r2, M.b(z)); return torch.logsumexp((S + f1[..., None] + f2[:, :, None]).flatten(2), 2)
def run(kind, jobs, STEPS=int(os.environ.get('STEPS', 3000)), BS=256):
    EV = STEPS // 12
    d = torch.load(DATA); X, B, V, tr = d['X'].to(dev), d['B'].to(dev), d['V'].to(dev), d['triple'].to(dev); f = d['f1'] if kind == 1 else d['f2']; O = S0 + os.environ.get('WOUT', f'weak{kind}'); os.makedirs(O, exist_ok=True); big = len(X) * len(tr) > 2e9; sets = [set(q) for q in f] if big else None; has = None if big else torch.zeros(len(X), len(tr), dtype=torch.bool, device=dev)
    for i, q in enumerate([] if big else d['f1']): has[i, torch.tensor(q, device=dev, dtype=torch.long)] = True
    tri, hel = [i for i in range(d['ntr']) if f[i]], [i for i in range(d['ntr'], len(f)) if f[i]]; print('kind', kind, 'photos', len(tri), 'held', len(hel), flush=True); shutil.copy(A[2] + '/I_s0.pt', O + '/I_s0.pt'); [shutil.copy(f'{A[2]}/I_s{s}.pt', f'{O}/I_s{s}.pt') for s in (1, 2)]
    REL, L_, hits = os.environ.get('RELWORD'), tr.tolist(), []
    def loss(M, ix, rng):
        t = torch.tensor([rng.choice(f[i]) for i in ix], device=dev).view(len(ix), kind); i = torch.tensor(ix, device=dev); q = tr[t]; s = score(M, X[i].float(), B[i], V[i], q[..., :2], q[..., 2:], kind == 2); same = torch.tensor([[a in sets[j] for j in ix] for a in t[:, 0].tolist()], device=dev) if big else has[i][:, t].all(2).T; eye = torch.eye(len(ix), dtype=torch.bool, device=dev); s = s.masked_fill(same & ~eye, -1e4); y = torch.arange(len(ix), device=dev)
        l, hit = (F.cross_entropy(s, y) + F.cross_entropy(s.T, y)) / 2, (s.argmax(1) == y).float().mean()
        if REL:
            me = q[:, 0]; ot = torch.tensor([[rng.randrange(len(ix)) for _ in range(31)] for _ in ix], device=dev); P = torch.cat([me[:, None, 2:], me[ot][..., 2:]], 1); true = [{tuple(L_[a][2:]) for a in f[j] if L_[a][:2] == L_[c][:2]} for j, c in zip(ix, t[:, 0].tolist())]; bad = torch.tensor([[tuple(p) in w for p in row] for w, row in zip(true, P.tolist())], device=dev); bad[:, 0] = False
            o = own(M, X[i].float(), B[i], V[i], me[:, :2], P).masked_fill(bad, -1e4); l = l + F.cross_entropy(o, torch.zeros(len(ix), dtype=torch.long, device=dev)); hits.append((o.argmax(1) == 0).float().mean().item())
        return l, hit
    for a, sd in (j.split(':') for j in jobs):
        fn = f'{O}/{a}_s{sd}.pt'
        if os.path.exists(fn): print('have', fn); continue
        torch.manual_seed(int(sd)); rng = random.Random(int(sd)); M = Jn.Joint(d['nn'], d['nt'], a).to(dev); opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS); best, t0, hist, tot = (1e9,), time.time(), [], 0.
        for k in range(STEPS):
            M.train(); l, _ = loss(M, rng.sample(tri, BS), rng); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 5.); opt.step(); sch.step(); tot += l.item()
            if k % EV == EV - 1:
                M.eval(); r2 = random.Random(0)
                with torch.no_grad(): h = [loss(M, hel[q:q + BS] if q + BS <= len(hel) else hel[-BS:], r2) for q in (0, BS) for _ in range(4)]
                rw = sum(hits[-len(h):]) / len(h) if REL else 0; hl = sum(x[0].item() for x in h) / len(h); hist.append(round(hl, 3)); acc = sum(x[1].item() for x in h) / len(h)
                if hl < best[0]: best = (hl, k + 1, {q: x.clone() for q, x in M.state_dict().items()}, acc, rw)
                if k == EV - 1: print(f'{a}:{sd} {EV} steps {time.time() - t0:.0f}s loss {tot / EV:.3f} held {hl:.3f}', flush=True)
                last, tot = tot / EV, 0.
        print(f'W{kind} {a}:{sd} train {last:.3f} held {hist} best step {best[1]}, held-out photo found first {best[3]:.3f} relation word right {best[4]:.3f} {time.time() - t0:.0f}s', flush=True); K.save(dict(held=best[0], epoch=best[1], model=best[2]), fn)
def marks():
    W_ = os.environ.get('CELLS'); W_ = [('VG facts, labelled regions', 'weak1')] + [(t, f'weak_{k}') for k, t in (('VA', 'VG facts, automatic regions'), ('CL', 'captions, labelled regions'), ('CA', 'captions, automatic regions'))] if W_ else [('W1', 'weak1'), ('W2', 'weak2'), ('boxes', 'joint')]
    if os.environ.get('RELWORD'): W_ = [('L2', 'weak_L2'), ('L2+ relation word', 'weak_L2r'), ('D2', 'weak_D2'), ('D2+ relation word', 'weak_D2r'), ('V', 'weak1'), ('V+ relation word', 'weak_Vr')]
    if os.environ.get('SCALE'): W_ = [('captions, 9,500 photos, labelled', 'weak_CL'), ('D1 captions, 9,500 photos, detector', 'weak_D1'), ('D2 captions, all photos, detector', 'weak_D2'), ('L2 captions, all labelled photos', 'weak_L2')]
    if os.environ.get('WHY'): W_ = [('VG facts', 'weak1'), ('captions', 'weak_CL'), ('CG groundable captions', 'weak_CG'), ('VP VG facts, caption predicates', 'weak_VP'), ('V5 VG facts, random, as many as VP', 'weak_V5'), ('V2 VG facts, random, as many as CG', 'weak_V2')]
    n = 734; J = torch.randint(n, (10000, n), generator=torch.Generator().manual_seed(0)); Z = {k: torch.load(f'{S0}{o}/group_fresh.pt')[0] for k, o in W_}
    def ci(x): q = torch.cat([x[j].mean(1) for j in J.split(1000)]).quantile(torch.tensor([.025, .975]).double()); return x.mean().item(), q[0].item(), q[1].item()
    for kd in ('true', 'mix'):
        for w in Z: m = ci(Z[w][kd, 'J'][0] - Z[w][kd, 'C'][0]); print(f"WEAK {kd} {w}: C {Z[w][kd, 'C'][0].mean():.3f} J {Z[w][kd, 'J'][0].mean():.3f} geometry only {Z[w][kd, 'Jg'][0].mean():.3f} | J - C {m[0]:+.3f} [{m[1]:+.3f}, {m[2]:+.3f}]" + (f" <- MARK, needs +.05, lower > 0: {'PASS' if m[0] >= .05 and m[1] > 0 else 'MISS'}" if kd == 'true' and w != 'boxes' else ''))
    if os.environ.get('WHY') or os.environ.get('SCALE') or os.environ.get('RELWORD'):
        k = list(Z)
        for a, b in ((1, 0), (3, 2), (5, 4)) if os.environ.get('RELWORD') else ((2, 1), (3, 0)) if os.environ.get('SCALE') else ((4, 3), (5, 2)): m = ci((Z[k[a]]['true', 'J'][0] - Z[k[a]]['true', 'C'][0]) - (Z[k[b]]['true', 'J'][0] - Z[k[b]]['true', 'C'][0])); print(f'gain {k[a]} minus gain {k[b]}: {m[0]:+.3f} [{m[1]:+.3f}, {m[2]:+.3f}]')
    if 'W2' not in Z: return print('CELLS MARKED')
    m = ci(Z['W2']['true', 'J'][0] - Z['W1']['true', 'J'][0]); print('W2-J - W1-J: %+.3f [%+.3f, %+.3f]' % m); print('WEAK DONE')
if __name__ == '__main__': dict(prep=prep, cells=cells, run=lambda: run(int(A[4]), A[5:]), marks=marks)[A[3]]()
