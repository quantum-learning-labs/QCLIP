"""Joint pointer for relations (reports/2026-12-28_joint_pointer.md).  joint.py <regs> <out> prep | run <arm:seed>... | summary      arms I C J Jx"""
import sys, os, json, zipfile, pickle, collections, random, time, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import ptr; from ptr import K, dev, L; K.FEATS = os.environ['ENC_FEATS']; OUT = ptr.OUT; DATA = os.environ.get('REL', OUT + '/rel.pt')
def prep():
    import gg as G
    D = ptr.data(); st = pickle.load(open(G.ST, 'rb')); cn, ct = collections.Counter(), collections.Counter()
    for ss in st['train']:
        for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
    Vn, Vt = G.Vocab(cn, 3000), G.Vocab(ct, 2000); LM = json.load(open('out/gg/lemmas.json')); assert len(Vn) == D['nouns']
    N = lambda w: w if Vn(w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w
    def tok(p): t = [Vt(w if Vt(w) else LM['p'].get(w, w)) for w in p.lower().split() if w not in ('the', 'a', 'an')][:4]; return t + [-1] * (4 - len(t))
    old = D['old']; assert all(Vn(N(a)) == int(i) for nm, ii in zip(old['names'], old['noun']) for a, i in zip(nm, ii))
    imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; meta = {int(r['image_id']): r for r in json.load(open('data/vg/raw/image_data.json'))}; use = {r: 1 for r in D['train']}; use.update({r: 2 for r in D['held']}); assert not set(use) & set(old['row'].tolist())
    z = zipfile.ZipFile('data/vg/raw/relationships.json.zip'); out = {1: [], 2: []}; c = collections.Counter()
    for x in json.load(z.open(z.namelist()[0])):
        m = meta.get(int(x['image_id'])); r = imtr.get(int(m['coco_id'])) if m and m.get('coco_id') else None
        if r not in use: continue
        W, H = m['width'], m['height']; seen = set()
        for q in x['relationships']:
            nb = []
            for o in (q['subject'], q['object']): w = (o.get('name') or (o.get('names') or [''])[0]).lower().strip(); nb.append((Vn(N(w)), [o['x'] / W, o['y'] / H, (o['x'] + o['w']) / W, (o['y'] + o['h']) / H]))
            t = tok(q['predicate']); key = (nb[0][0], nb[1][0], *t, *[round(v, 3) for _, b in nb for v in b])
            if not nb[0][0] or not nb[1][0] or max(t) <= 0: c['unknown word'] += 1; continue
            if key in seen: c['repeated'] += 1; continue
            seen.add(key); out[use[r]].append((r, nb[0][0], nb[1][0], t, [nb[0][1], nb[1][1]])); c['used'] += 1
    f = lambda l: dict(row=torch.tensor([x[0] for x in l]), noun=torch.tensor([[x[1], x[2]] for x in l]), pred=torch.tensor([x[3] for x in l]), box=torch.tensor([x[4] for x in l]).clamp(0, 1))
    T = dict(row=old['row'], noun=old['noun'], pred=torch.tensor([tok(p) for p in old['pred']]), box=old['box']); print(dict(c), {k: len(v) for k, v in out.items()}, 'test predicates with no known word', int((T['pred'].max(1).values <= 0).sum()))
    ph = ptr.Photos(D, 'sam'); rows = torch.tensor(sorted(set(old['row'].tolist())) + D['held'] + D['train']); X, B, V = [], [], []; geom = __import__('gg').box_geom
    for q in rows.split(128):
        raw, (b, v, _) = ph.load(q); raw, b, v = raw.to(dev).float(), b.to(dev), v.to(dev); a, h = K.profile(b[..., 1], b[..., 3], L), K.profile(b[..., 0], b[..., 2], L); w = (a[..., None] * h[..., None, :]).flatten(2) + 1e-6
        X.append(F.normalize(torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), raw), dim=-1).flatten(2).half().cpu()); B.append((b / L).cpu()); V.append(v.cpu())
    at = torch.full((int(rows.max()) + 1,), -1); at[rows] = torch.arange(len(rows)); d = dict(train=f(out[1]), held=f(out[2]), test=T, X=torch.cat(X), B=torch.cat(B), V=torch.cat(V), nt=len(Vt), nn=len(Vn))
    for k in ('train', 'held', 'test'): d[k]['i'] = at[d[k]['row']]; assert (d[k]['i'] >= 0).all()
    K.save(d, DATA); print('PREP DONE', tuple(d['X'].shape))
class Joint(nn.Module):
    def __init__(s, nn_, nt, arm, d=256, k=64):
        super().__init__(); mlp = lambda i, h, o: nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(.1), nn.Linear(h, o)); s.arm = arm; s.h, s.g = mlp(260, 512, d), nn.Linear(260, 1); s.E = nn.Embedding(nn_, d); nn.init.normal_(s.E.weight, std=.1)
        if arm != 'I': s.Ec, s.Pc = nn.Embedding(nn_, 128), nn.Embedding(nt, 128); s.q = mlp(384, 512, 2 * d); [nn.init.normal_(e.weight, std=.1) for e in (s.Ec, s.Pc)]; nn.init.zeros_(s.q[-1].weight); nn.init.zeros_(s.q[-1].bias)
        if arm[0] == 'J': s.a, s.b, s.pg = nn.Linear(260, k), nn.Linear(260, k), mlp(12, 128, k); s.r = mlp(384, 256, 2 * k); nn.init.zeros_(s.r[-1].weight); nn.init.zeros_(s.r[-1].bias)
    def pair(s, b):
        """relative geometry of all pairs [Q, M, M, 12]"""
        c, w = (b[..., :2] + b[..., 2:]) / 2, (b[..., 2:] - b[..., :2]).clamp(min=1e-3); A, B = b[:, :, None], b[:, None]; both = (torch.minimum(A[..., 2:], B[..., 2:]) - torch.maximum(A[..., :2], B[..., :2])).clamp(min=0).prod(-1); ar = w.prod(-1); aa, bb = ar[:, :, None].expand_as(both), ar[:, None].expand_as(both); d = c[:, None] - c[:, :, None]
        return torch.cat([d, d / w[:, :, None], d / w[:, None], (w.log()[:, None] - w.log()[:, :, None]), torch.stack([both / aa, both / bb, both / (aa + bb - both).clamp(min=1e-6), (d ** 2).sum(-1).sqrt()], -1)], -1).clamp(-5, 5)
    def forward(s, x, b, v, n, p):
        """log scores of all region pairs [Q, M, M]"""
        z = torch.cat([x, (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1); h, g = s.h(z), s.g(z)[..., 0]; q1, q2 = s.E(n[:, 0]), s.E(n[:, 1])
        if s.arm != 'I': m = (p > 0).float()[..., None]; t = torch.cat([s.Ec(n[:, 0]), (s.Pc(p.clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1), s.Ec(n[:, 1])], -1); e1, e2 = s.q(t).chunk(2, -1); q1, q2 = q1 + e1, q2 + e2
        f1, f2 = [((h * q[:, None]).sum(-1) + g).masked_fill(~v, K.NEG) for q in (q1, q2)]; S = f1[:, :, None] + f2[:, None]
        if s.arm[0] == 'J':
            zz, bb = (z.roll(1, 0), b.roll(1, 0)) if s.arm == 'Jx' else (z, b); r1, r2 = s.r(t).chunk(2, -1); S = S + torch.einsum('qmnk,qk->qmn', s.pg(s.pair(bb)), r1) + torch.einsum('qmk,qnk->qmn', s.a(zz) * r2[:, None], s.b(zz))
        return S
def get(d, t, j): i = t['i'][j]; return d['X'][i].float(), d['B'][i], d['V'][i], t['noun'][j], t['pred'][j], t['box'][j]
def right(b, v, box): return [(K.iou(box[:, k, None], b) >= .5) & v for k in (0, 1)]
@torch.no_grad()
def test(M, d, t):
    o = collections.defaultdict(list)
    for j in torch.arange(len(t['i']), device=dev).split(512):
        x, b, v, n, p, box = get(d, t, j); S = M(x, b, v, n, p); y1, y2 = right(b, v, box); m = b.shape[1]
        for nm, s_ in (('', S), ('diff', S.masked_fill(torch.eye(m, dtype=torch.bool, device=dev), 3 * K.NEG))): k = s_.flatten(1).argmax(1); a, c = k // m, k % m; h1, h2 = y1.gather(1, a[:, None])[:, 0], y2.gather(1, c[:, None])[:, 0]; o['both' + nm].append(h1 & h2 & (a != c)); o['one' + nm].append((h1.float() + h2.float()) / 2)
        o['pick'].append(torch.stack([b[torch.arange(len(a)), a], b[torch.arange(len(c)), c]], 1))
    return {k: torch.cat(x).float().cpu() for k, x in o.items()}
def run(jobs, EP=12, BS=1024):
    d = torch.load(DATA); g = lambda t: {k: x.to(dev) for k, x in t.items()}; d = {k: g(x) if isinstance(x, dict) else x.to(dev) if torch.is_tensor(x) else x for k, x in d.items()}; t = d['train']; ok = torch.cat([(lambda r: r[0].any(1) & r[1].any(1))(right(d['B'][t['i'][j]], d['V'][t['i'][j]], t['box'][j])) for j in torch.arange(len(t['i']), device=dev).split(4096)]).nonzero().flatten(); print('training relations', len(t['i']), 'with regions for both', len(ok), 'held', len(d['held']['i']), flush=True)
    nph = int(os.environ.get('PHOTOS', 9500))
    if nph < 9500: keep = torch.tensor(sorted(ptr.data()['train'][:nph]), device=dev); n0 = len(ok); ok = ok[torch.isin(t['row'][ok], keep)]; EP = round(EP * (n0 // BS) / (len(ok) // BS)); print(nph, 'photos', len(ok), 'relations', EP, 'epochs')
    for a, sd in (j.split(':') for j in jobs):
        f = f'{OUT}/{a}_s{sd}.pt'
        if os.path.exists(f): print('have', f); continue
        torch.manual_seed(int(sd)); M = Joint(d['nn'], d['nt'], a).to(dev); opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=1e-2); steps = len(ok) // BS; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EP * steps); best = (-1,); t0 = time.time(); hist = []
        for e in range(EP):
            M.train(); tot = 0.
            for j in ok[torch.randperm(len(ok), device=dev)][:steps * BS].split(BS):
                x, b, v, n, p, box = get(d, t, j); S = M(x, b, v, n, p).flatten(1); y1, y2 = right(b, v, box); y = (y1[:, :, None] & y2[:, None]).flatten(1); l = (torch.logsumexp(S, 1) - torch.logsumexp(S.masked_fill(~y, 3 * K.NEG), 1)).mean(); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 5.); opt.step(); sch.step(); tot += l.item()
            M.eval(); h = test(M, d, d['held'])['both'].mean().item(); hist.append(round(h, 3))
            if h > best[0]: best = (h, e, {k: x.clone() for k, x in M.state_dict().items()})
        M.load_state_dict(best[2]); r = test(M, d, d['test']); print(f"{a}:{sd} loss {tot / steps:.3f} held-out both {hist} best epoch {best[1]} | test one {r['one'].mean():.3f} both {r['both'].mean():.3f} (two different regions forced {r['bothdiff'].mean():.3f}) {time.time() - t0:.0f}s", flush=True); K.save(dict(res=r, held=best[0], epoch=best[1], model=best[2]), f)
def summary():
    it = ptr.data()['old']; u, inv = torch.unique(it['row'], return_inverse=True); cnt = torch.bincount(inv).float(); J = torch.randint(len(u), (10000, len(u)), generator=torch.Generator().manual_seed(0)); once = it['once']; A = ('I', 'C', 'J', 'Jx'); X = {a: [torch.load(f'{OUT}/{a}_s{s}.pt', map_location='cpu') for s in range(3)] for a in A}; m = lambda a, k: torch.stack([x['res'][k] for x in X[a]]).mean(0)
    def ci(d, k=None): k = torch.ones(len(d)) if k is None else k.float(); s, c = torch.zeros(len(u)).index_add_(0, inv, d * k), torch.zeros(len(u)).index_add_(0, inv, k); t = s[J].sum(1) / c[J].sum(1); a, b, e = (d * k).sum().item() / k.sum().item(), *t.quantile(torch.tensor([.025, .975])).tolist(); return f'{a:+.3f} [{b:+.3f}, {e:+.3f}]', a, b
    for a in A: print(f"{a:3s} one {m(a, 'one').mean():.3f} both {m(a, 'both').mean():.3f} (seeds {' '.join('%.3f' % x['res']['both'].mean() for x in X[a])}) | names once {m(a, 'both')[once].mean():.3f}, a name repeated {m(a, 'both')[~once].mean():.3f} | different regions forced {m(a, 'bothdiff').mean():.3f} | held-out both {sum(x['held'] for x in X[a]) / 3:.3f}")
    for a, b in (('J', 'C'), ('C', 'I'), ('J', 'I'), ('J', 'Jx'), ('Jx', 'C')):
        d = m(a, 'both') - m(b, 'both'); s, v, lo = ci(d); print(f"  {a} - {b}: both {s}" + (f" <- MARK, needs +.030 and lower limit > 0: {'PASS' if v >= .03 and lo > 0 else 'FAIL'}" if (a, b) == ('J', 'C') else '') + f" | names once {ci(d, once)[0]} | repeated {ci(d, ~once)[0]} | different regions forced {ci(m(a, 'bothdiff') - m(b, 'bothdiff'))[0]} | one {ci(m(a, 'one') - m(b, 'one'))[0]}")
    print('JOINT SUMMARY DONE')
if __name__ == '__main__': dict(prep=prep, run=lambda: run(ptr.args), summary=summary)[ptr.cmd]()
