"""Loops of facts on labelled regions (reports/2026-12-29_loops.md).  loops.py <regs dir (unused)> <joint out> <3|4>"""
import os, sys, io, json, itertools, collections, zipfile, random, pickle, time, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); E = os.path.abspath(HERE + '/../../..'); A = sys.argv[:]; Ln = int(A[3])
import joint as Jn; import ptr; from ptr import K, dev, L; import gg as G; from PIL import Image
O = A[2]; src = open(HERE + '/group.py').read(); W = dict(K=K, dev=dev, torch=torch, F=F, sys=sys, np=__import__('numpy'), Image=Image); exec('@torch.no_grad()\ndef feats' + src.split('@torch.no_grad()\ndef feats')[1].split('def prep')[0], W); t0 = time.time()
D = ptr.data(); full = torch.load(K.OUT + 'items.pt', weights_only=False); imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; meta = {int(r['image_id']): r for r in json.load(open('data/vg/raw/image_data.json'))}
used = set(D['train']) | set(D['held']); [used.update(full[k]['row'].tolist()) for k in ('old', 'select', 'sealed')]; d0 = torch.load(Jn.DATA, mmap=True); st = pickle.load(open(G.ST, 'rb')); cn, ct = collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
Vn, Vt = G.Vocab(cn, 3000), G.Vocab(ct, 2000); LM = json.load(open('out/gg/lemmas.json')); assert (len(Vn), len(Vt)) == (d0['nn'], d0['nt'])
def N(w): return Vn(w if Vn(w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w)
def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.split() if w not in ('the', 'a', 'an')][:4]; return t + [-1] * (4 - len(t))
nm = lambda o: (o.get('name') or (o.get('names') or [''])[0]).lower().strip()
def iou(a, b): w = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])); return w / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w)
rng = random.Random(Ln); T = {}
for im in json.load(open('data/vg/raw/relationships.json')):
    i = int(im['image_id']); m = meta[i]; r_ = imtr.get(int(m['coco_id'])) if m.get('coco_id') else None
    if r_ is None or r_ in used or r_ in T: continue
    node = []
    def idx(o):
        n, b = nm(o), (o['x'], o['y'], o['x'] + o['w'], o['y'] + o['h'])
        for k, (q, c) in enumerate(node):
            if q == n and iou(b, c) > .5: return k
        node.append((n, b)); return len(node) - 1
    Ed = {}
    for r in im['relationships']:
        if nm(r['subject']) and nm(r['object']):
            a, b = idx(r['subject']), idx(r['object'])
            if a != b: Ed.setdefault(frozenset((a, b)), (a, r['predicate'].lower().strip(), b))
    Adj, lab, name = collections.defaultdict(set), collections.defaultdict(set), [n for n, _ in node]
    for a, p, b in Ed.values(): Adj[a].add(b); Adj[b].add(a); lab[name[a], p, name[b]].add((a, b))
    if Ln == 3: loops = [(a, b, c) for a in Adj for b, c in itertools.combinations(sorted(Adj[a]), 2) if a < b and c in Adj[b]]
    else: loops = [(a, b, c, d) for a, c in itertools.combinations(sorted(Adj), 2) for b, d in itertools.combinations(sorted(Adj[a] & Adj[c]), 2) if a < b]
    cand = []
    for t in loops:
        facts = [Ed[frozenset((t[k], t[(k + 1) % Ln]))] for k in range(Ln)]
        if not all(N(name[k]) for k in t) or not all(max(tok(p)) > 0 for _, p, _ in facts): continue
        step = [lab[name[a], p, name[b]] if a == t[k] else {(y, x) for x, y in lab[name[a], p, name[b]]} for k, (a, p, b) in enumerate(facts)]
        for s in range(Ln):
            ok = [(k,) for k in range(len(node)) if name[k] == name[t[s]]]
            for j in range(Ln): ok = [w + (y,) for w in ok for x, y in step[(s + j) % Ln] if x == w[-1]][:500]
            for w in ok:
                if w[0] == w[-1] or len(set(w)) < len(w): continue
                Q = set(w); cl = [(k,) for k in Q if name[k] == name[t[0]]]
                for j in range(Ln): cl = [z + (y,) for z in cl for x, y in step[j] if x == z[-1] and y in Q]
                if not any(z[0] == z[-1] for z in cl): cand.append((t, w, [(int(a == t[k]), p) for k, (a, p, b) in enumerate(facts)]))
    if cand: t, w, f = rng.choice(cand); T[r_] = dict(i=i, names=name, box=[[b[0] / m['width'], b[1] / m['height'], b[2] / m['width'], b[3] / m['height']] for _, b in node], loop=t, open=w, facts=f)
IT = [T[k] for k in sorted(T)]; rng.shuffle(IT); print(f'{Ln}-loops: photos with a usable item {len(IT)} {time.time() - t0:.0f}s', flush=True); IT = IT[:1500]; json.dump(IT, open(f'{E}/out/enc/sam/loops{Ln}_items.json', 'w'))
z = zipfile.ZipFile('data/mscoco/raw/images/train2017.zip'); X = []
for k in range(0, len(IT), 250):
    q = W['feats']([Image.open(io.BytesIO(z.read(f"train2017/{int(meta[x['i']]['coco_id']):012d}.jpg"))).convert('RGB') for x in IT[k:k + 250]])
    for x, raw in zip(IT[k:k + 250], q):
        b = torch.tensor(x['box'], device=dev).clamp(0, 1); a, h = K.profile(b[:, 1] * L, b[:, 3] * L, L), K.profile(b[:, 0] * L, b[:, 2] * L, L); w = (a[..., None] * h[:, None]).flatten(1) + 1e-6; X.append((F.normalize(torch.einsum('mp,psd->msd', w / w.sum(-1, keepdim=True), raw.to(dev).float()), dim=-1).flatten(1), b))
print(f'features {time.time() - t0:.0f}s, regions per photo {sum(len(x[1]) for x in X) / len(X):.1f}', flush=True)
def parts(M, x, x_, b_):
    """per node: noun score [Ln, m]; per step k -> k+1: log pair factor [Ln, m, m] without the noun scores"""
    n = torch.tensor([N(x['names'][k]) for k in x['loop']], device=dev); f = x['facts']; nx = n.roll(-1); s1 = torch.tensor([q[0] for q in f], device=dev).bool(); nn_ = torch.stack([torch.where(s1, n, nx), torch.where(s1, nx, n)], 1); p = torch.tensor([tok(q[1]) for q in f], device=dev)
    S = M(x_.expand(Ln, *x_.shape), b_.expand(Ln, *b_.shape), torch.ones(Ln, len(b_), dtype=torch.bool, device=dev), nn_, p).double(); z = torch.cat([x_, (b_[:, :2] + b_[:, 2:]) / 2, b_[:, 2:] - b_[:, :2]], -1); u = (M.E(n) @ M.h(z).T + M.g(z)[:, 0]).double()
    S = torch.where(s1[:, None, None], S, S.transpose(1, 2)); return u, S - u[:, :, None] - u.roll(-1, 0)[:, None]
def scores(u, P):
    """log Z of each arm minus the nouns alone"""
    u = u - torch.logsumexp(u, 1, keepdim=True); Q = u[:, :, None] + P; lm = lambda a, b: torch.logsumexp(a[:, :, None] + b[None], 1); chain = lambda ks: __import__('functools').reduce(lm, [Q[k] for k in ks]); o = {}
    end = lambda ks: chain(ks) + u[(ks[-1] + 1) % Ln][None]
    o['N'] = sum(torch.logsumexp((Q[k] + u[(k + 1) % Ln][None]).flatten(), 0) for k in range(Ln)); rot = [[(s + j) % Ln for j in range(Ln)] for s in range(Ln)]
    o['D'] = torch.stack([torch.logsumexp(end(r[:-1]).flatten(), 0) for r in rot]).mean(); o['O'] = torch.stack([torch.logsumexp(end(r).flatten(), 0) for r in rot]).mean(); M_ = chain(rot[0]); o['X'] = torch.logsumexp(M_.diagonal(), 0); c = M_.max(); v = torch.ones(len(M_), dtype=torch.float64, device=dev); T_ = (M_ - c).exp()
    for _ in range(300): v = T_ @ v; g = v.norm(); v = v / g
    o['B'] = g.log() + c; return o
def marg(u, P):
    """per-node beliefs of each arm [Ln, m]"""
    Q = u[:, :, None] + P; lm = lambda a, b: torch.logsumexp(a[:, :, None] + b[None], 1); o = {k: [] for k in 'NDOXB'}
    for s in range(Ln):
        M_ = None
        for j in range(Ln): M_ = Q[(s + j) % Ln] if M_ is None else lm(M_, Q[(s + j) % Ln])
        o['X'].append(M_.diagonal()); T_ = (M_ - M_.max()).exp(); a = torch.ones(len(M_), dtype=torch.float64, device=dev); b = a.clone()
        for _ in range(300): a = T_ @ a; a = a / a.norm(); b = T_.T @ b; b = b / b.norm()
        o['B'].append((a + 1e-300).log() + (b + 1e-300).log()); f_, k_ = torch.logsumexp(P[s] + u[(s + 1) % Ln][None], 1), torch.logsumexp(P[s - 1] + u[s - 1][:, None], 0); o['N'].append(torch.logaddexp(torch.log_softmax(u[s] + f_, 0), torch.log_softmax(u[s] + k_, 0))); o['O'].append(torch.logaddexp(torch.log_softmax(torch.logsumexp(M_ + u[s][None], 1), 0), torch.log_softmax(torch.logsumexp(M_ + u[s][None], 0), 0)))
    return {k: torch.stack(v) for k, v in o.items() if v}
def dropped(u, P):
    """beliefs with fact d dropped: exact on the remaining chain, for every d"""
    r = []
    for d in range(Ln): q = P.clone(); q[d] = 0; r.append(marg(u, q)['X'])
    return r
acc = lambda d: (d > 1e-9).double() + .5 * (d.abs() <= 1e-9).double(); R = {k: torch.zeros(3, len(IT)) for k in 'NDOBX'}; R2 = {k: torch.zeros(3, len(IT)) for k in 'NDOBX'}; gap = []
with torch.no_grad():
    for s in range(3):
        M = Jn.Joint(d0['nn'], d0['nt'], 'J').to(dev); M.load_state_dict(torch.load(f'{O}/J_s{s}.pt', map_location=dev)['model']); M.eval()
        for i, (x, (x_, b_)) in enumerate(zip(IT, X)):
            u, P = parts(M, x, x_, b_); sub = lambda ks: (lambda k: (u[:, k], P[:, k][:, :, k]))(torch.tensor(sorted(set(ks)), device=dev)); a, b = sub(x['loop']), sub(x['open']); sa, sb = scores(*a), scores(*b)
            if i < 5 and s == 0:
                v = a[0] - torch.logsumexp(a[0], 1, keepdim=True); bf = torch.logsumexp(torch.stack([sum(v[k, w[k]] + a[1][k, w[k], w[(k + 1) % Ln]] for k in range(Ln)) for w in itertools.product(range(v.shape[1]), repeat=Ln)]), 0); assert abs(bf - sa['X']) < 1e-8, (bf, sa['X'])
            for k in R: R[k][s, i] = acc(sa[k] - sb[k])
            gap.append((sa['X'] - sa['B']).item()); g = K.iou(b_[list(x['loop'])][:, None], b_[None]) >= .5; ok = lambda q: g.gather(1, q.argmax(1)[:, None]).all().float(); m = marg(u, P)
            for k in 'NOBX': R2[k][s, i] = ok(m[k])
            R2['D'][s, i] = torch.stack([ok(q) for q in dropped(u, P)]).mean()
        print(f'seed {s} {time.time() - t0:.0f}s', {k: round(v[s].mean().item(), 3) for k, v in R.items()}, 'pointing', {k: round(v[s].mean().item(), 3) for k, v in R2.items()}, flush=True)
n = len(IT); J = torch.randint(n, (10000, n), generator=torch.Generator().manual_seed(0))
def ci(d): q = torch.cat([d[j].mean(1) for j in J.split(500)]).quantile(torch.tensor([.025, .975])); return d.mean().item(), q[0].item(), q[1].item()
print(f'LOOP {Ln}: brute force agrees; {n} items; mean log tr M - log lambda_1 on A {sum(gap) / len(gap):.4f}, above .1 in {sum(g > .1 for g in gap) / len(gap):.3f}')
for t, Z in (('which set holds the loop', R), ('pointing, all nodes right', R2)):
    print(f'LOOP {Ln} {t}: ' + ' '.join(f'{k} {v.mean():.3f}' for k, v in Z.items()))
    for a, b, need in (('X', 'O', .1), ('X', 'B', .03), ('X', 'D', None), ('X', 'N', None), ('B', 'O', None)):
        m, lo, hi = ci((Z[a] - Z[b]).mean(0)); print(f'   {a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]' + (f' <- MARK, needs +{need}, lower > 0: {"PASS" if m >= need and lo > 0 else "MISS"}' if need and Z is R else ''))
torch.save(dict(R=R, R2=R2), f'{O}/loops{Ln}.pt'); print(f'LOOPS DONE {time.time() - t0:.0f}s')
