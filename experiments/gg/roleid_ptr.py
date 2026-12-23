"""Second part of roleid.py: is it the corpus or the pointer?  VG relations fed as if they were captions, through GG's frozen pointer over the detector sites
(vgp), against COCO captions (cap); n = with the word potential; w = word potential only (direction entropy left after the words).
Why does GG not learn image-driven direction?  Role head x training signal, scored on direction-balanced relations (word-only rule = .5 by construction):
  head   quad = GG's own (linear 518 -> 64, normalised, shared + rank-4 per-token quadratic) | mlp = 2-layer potential, same per-token interface
  signal vg = supervised on true VG boxes | cap = COCO captions through GG's frozen pointer, -log sum_ab N(a,b) sigma(D_ab) | capx = cap with co-argument exclusion
         capn = cap + a noun-word potential eta(n_s) - eta(n_o) inside D during training (dropped at test), so the site part has to explain only what the words do not."""
import sys, os, json, pickle, collections, math, torch, random, numpy as np
import torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__)); import gg as G
D = G.D; dev = 'cuda'; torch.manual_seed(0); random.seed(0)
st = pickle.load(open(G.ST, 'rb')); cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss: cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(cn, 3000), 'm': G.Vocab(cm, 2000), 't': G.Vocab(ct, 2000)}
def load(run):
    a = json.loads(open(f'out/gg/runs/{run}/log.txt').readline()[5:].replace("'", '"').replace('True', 'true').replace('False', 'false'))
    m = G.GG(V, a['arm'], d=a['d'], noglobal=a.get('noglobal', False), excl=a.get('excl', False)).to(dev); m.load_state_dict(torch.load(f'out/gg/runs/{run}/best.pt', map_location=dev)); return m.eval()
Sev = G.sites(D + 'react/graphs_eval.pt', D + 'react/crops_eval.pt'); mp = {int(k): int(v) for k, v in torch.load(D + 'react/img_aro.pt', weights_only=False).items()}
P = torch.load('out/gg/probe/data.pt', weights_only=False); X, Gm = P['X'].float().to(dev), P['G'].to(dev); XG = torch.cat([X, Gm], 1)
meta = {int(r['image_id']): (r['width'], r['height']) for r in json.load(open(D + 'vg/raw/image_data.json'))}
art = lambda p: ' '.join(w for w in p.split() if w not in ('the', 'a', 'an'))
prior = {t: torch.stack([torch.load(f'out/gg/board/text_blind_e30_s{s}.pt', weights_only=False)[t]['true'] for s in range(4)]).mean(0) for t in ('aro_rel', 'aro_att')}

import structure as S_; S_.set_lemmas(json.load(open('out/gg/lemmas.json'))); LM = json.load(open('out/gg/lemmas.json'))
SYM = {'near', 'next to', 'beside', 'with', 'and', 'by', 'touching', 'close to', 'around', 'along', 'at', 'of', 'against', 'besides', 'alongside', 'in', 'have', 'has', 'are', 'is', 'together', 'talking to', 'facing'}
rel = [(a, b, art(p), s, o, i) for a, b, p, s, o, i in P['rel']]; pc = collections.Counter(r[2] for r in rel); PV = {w: k + 1 for k, (w, _) in enumerate(pc.most_common(600))}
im = sorted({r[5] for r in rel}); random.Random(0).shuffle(im); ho = set(im[:len(im) // 2]); tr = [r for r in rel if r[5] not in ho]; grp = collections.defaultdict(lambda: ([], []))
for r in rel:
    if r[5] in ho and r[3] != r[4] and r[2] in PV and r[2] not in SYM: k_ = tuple(sorted(r[3:5])); grp[(r[2], *k_)][int(r[3] != k_[0])].append(r)
te = []                                                                        # balanced: per (predicate, unordered noun pair) equally many of each direction, so any word-only rule scores exactly .5
for g_ in grp.values(): n_ = min(map(len, g_)); te += [r for h_ in g_ for r in random.Random(1).sample(h_, n_)]
print('word types with both directions', sum(min(map(len, g_)) > 0 for g_ in grp.values()), 'word-only accuracy bound .5; items', len(te), flush=True)
lem = lambda w: LM.get(w, w) if isinstance(LM, dict) else w
def toks(p): return ([V['t'](w) if V['t'](w) else V['t'](str(lem(w))) for w in p.split()] + [0] * 4)[:4]
tk = torch.tensor([[t if t else -1 for t in toks(r[2])] for r in te], device=dev)
o_ = tk.sort(1, descending=True); tk = o_.values; known = (tk[:, 0] >= 0).cpu()       # known tokens first, padding last
sp = torch.tensor([r[2] in ('to left of', 'to right of', 'left of', 'right of', 'above', 'below', 'over', 'under', 'on top of', 'on left side of', 'on right side of', 'on right of', 'on left of', 'beneath', 'underneath') for r in te])
print('test relations', len(te), 'predicate known to GG', int(known.sum()), 'geometric', int(sp.sum()), collections.Counter(r[2] for r in te).most_common(14), flush=True)

SEED = int(sys.argv[1]); torch.manual_seed(SEED); Vt = len(V['t'])
class Head(nn.Module):
    def __init__(s, kind, d=64, r=4):
        super().__init__(); s.kind = kind
        if kind == 'quad': s.enc = nn.Linear(518, d); s.A = nn.Parameter(torch.zeros(d, d)); s.U = nn.Parameter(torch.randn(Vt, r, d) * .3); s.sg = nn.Parameter(torch.zeros(Vt, r))
        else: s.h = nn.Sequential(nn.Linear(518, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 129)); s.p = nn.Embedding(Vt, 128); s.p.weight.data.mul_(.3)
        s.wn = nn.Embedding(len(V['n']), 32); s.pn = nn.Embedding(Vt, 33); nn.init.zeros_(s.pn.weight)
    def eta(s, x, t):                                       # x [B, M, 518], t [B, T] (-1 pad) -> [B, M]
        tm = (t >= 0).float(); t = t.clamp(min=0)
        if s.kind == 'quad':
            f = F.normalize(s.enc(x), dim=-1); return torch.einsum('bmd,de,bme->bm', f, s.A, f) + torch.einsum('btm,bt->bm', (torch.einsum('btrd,bmd->btrm', s.U[t], f).pow(2) * s.sg[t][..., None]).sum(2), tm)
        h = s.h(x); return h[..., 128] + (h[..., :128] * (s.p(t) * tm[..., None]).sum(1)[:, None]).sum(-1)
    def word(s, n, t): tm = (t >= 0).float()[..., None]; q = (s.pn(t.clamp(min=0)) * tm).sum(1); return (s.wn(n) * q[:, :32]).sum(-1)
T_ = lambda q, f: torch.tensor([f(r) for r in q], device=dev); a, b, p = T_(tr, lambda r: r[0]), T_(tr, lambda r: r[1]), T_(tr, lambda r: 0); A, B, Pp = T_(te, lambda r: r[0]), T_(te, lambda r: r[1]), T_(te, lambda r: 0)
XT = torch.stack([XG[A], XG[B]], 1); cl = torch.tensor([r[5] for r in te]); res = {}
def rep(n, d):
    w = ((d > 0).float() + .5 * (d == 0).float()).cpu(); r = {}
    for sn, m in (('all', known), ('geometric', known & sp), ('other', known & ~sp)):
        u, inv = torch.unique(cl[m], return_inverse=True); s = torch.zeros(len(u)).index_add_(0, inv, w[m]); c = torch.zeros(len(u)).index_add_(0, inv, torch.ones(int(m.sum())))
        q = torch.randint(len(u), (1000, len(u)), generator=torch.Generator().manual_seed(0)); bt = (s[q].sum(1) / c[q].sum(1)).sort().values; r[sn] = [round(w[m].mean().item(), 3), round(bt[25].item(), 3), round(bt[975].item(), 3), int(m.sum())]
    res[n] = r; print(n, r, flush=True)

import time; t0 = time.time()
ptk = {}
def tkof(p):
    if p not in ptk: q = sorted(toks(p), reverse=True); ptk[p] = [z if z else -1 for z in q]
    return ptk[p]
tt = torch.tensor([tkof(r[2]) for r in tr], device=dev); ok = tt[:, 0] >= 0; a, b, tt = a[ok], b[ok], tt[ok]; XG[:, 517] = 1; XT[..., 517] = 1
# caption frames: first frame of each training caption, pointer = frozen GG noun posterior (both nouns + their modifiers + the symmetric predicate head)
Str = G.sites(D + 'react/graphs_train.pt', D + 'react/crops_train.pt'); imtr = {int(k): int(v) for k, v in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}
excl = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); tr_df = pickle.load(open(D + 'mscoco/processed/tn/train.pkl', 'rb'))
cap = [(int(imtr[int(i)]), s) for i, ss in zip(tr_df['image_id'], st['train']) if int(i) in imtr and int(i) not in excl for s in ss if s['frames'] and s['frames'][0][0] < G.K and s['frames'][0][2] < G.K]
coco = {int(x['image_id']): int(x['coco_id']) for x in json.load(open(D + 'vg/raw/image_data.json')) if x.get('coco_id')}
def noun(w):
    for z in (w, str(lem(w)), w.split()[-1], str(lem(w.split()[-1]))):
        if V['n'](z): return z
def ptoks(p): return ' '.join(w if V['t'](w) else str(lem(w)) for w in p.split())
vgf = []
for r_ in tr:
    n1, n2, c_ = noun(r_[3]), noun(r_[4]), coco.get(r_[5])
    if n1 and n2 and n1 != n2 and c_ in imtr: vgf.append((imtr[c_], dict(nouns=[n1, n2], mods=[[], []], frames=[(0, ptoks(r_[2]), 1)])))
print('VG relations usable as captions', len(vgf), 'of', len(tr), '| caption frames', len(cap), flush=True)
random.Random(1).shuffle(cap); cap = cap[:len(vgf)]; fr = cap + vgf; nC = len(cap); CI = torch.tensor([f[0] for f in fr]); C = G.encode_all([f[1] for f in fr], V); print(f'data ready {time.time() - t0:.0f}s', flush=True); g = load('gg_e30d64_s0')
@torch.no_grad()
def batch(q):
    s = g.image_state(Str, CI[q], dev); n, md, f, tok, _ = (c[q].to(dev) for c in C); r = torch.arange(len(q), device=dev); u = []
    lp = lambda nm: torch.einsum('bmd,bd->bm', s['phi'], F.normalize(getattr(g, 'E_' + nm[0]), dim=-1)[nm[1]]).pow(2)
    T = g.tables(s['phi'])
    for z in (0, 1):
        k = f[:, 0, z]; w = md[r, k]; u.append(s['logpi'] + T['n'][r, :, n[r, k]] + (T['m'][r[:, None], :, w.clamp(min=0)] * (w >= 0)[..., None]).sum(1))
    t = tok[:, 0]; N = u[0][:, :, None] + u[1][:, None] + sum(T['t'][r, :, :, t[:, z].clamp(min=0)] * (t[:, z] >= 0)[:, None, None] for z in range(G.TT))
    N = N.masked_fill(~(s['valid'][:, :, None] & s['valid'][:, None]), -1e4); gm = Str['geom'][CI[q]].to(dev).clone(); gl = torch.tensor([.5, .5, 1, 1, 0, 1.], device=dev).expand(len(q), 1, 6); lx = G.GG.log_excl(torch.cat([gl[..., :4], gm[..., :4]], 1)); gm[..., 5] = 1
    x = torch.cat([torch.zeros(len(q), 1, 518, device=dev), torch.cat([F.normalize(Str['glob'][CI[q]].to(dev).float(), dim=-1)[:, None], gl], -1), torch.cat([F.normalize(Str['feat'][CI[q]].to(dev).float(), dim=-1), gm], -1)], 1)
    return x, t, N, lx, n[r, f[:, 0, 0]], n[r, f[:, 0, 1]]
arms = [('vg', 'quad'), ('vg', 'mlp')] + [(c + z, 'mlp') for c in ('cap', 'vgp') for z in ('', 'n', 'w')]; H = {x: Head(x[1]).to(dev) for x in arms}; O = {x: torch.optim.AdamW(H[x].parameters(), 1e-3, weight_decay=1e-4) for x in arms}
for e in range(4):
    for i in torch.randperm(len(a), device=dev).split(1024):
        x = torch.stack([XG[a[i]], XG[b[i]]], 1)
        for k in arms[:2]: h = H[k].eta(x, tt[i]); l = -F.logsigmoid(h[:, 0] - h[:, 1]).mean(); O[k].zero_grad(); l.backward(); O[k].step()
print(f'supervised arms done {time.time() - t0:.0f}s', flush=True); con = collections.defaultdict(float); nb = 0
for e in range(4):
    PA, PB = torch.randperm(nC), torch.randperm(len(vgf)) + nC
    for qa, qb in zip(PA.split(1024), PB.split(1024)):
        if nb % 100 == 0: print(f'step {nb} {time.time() - t0:.0f}s', flush=True)
        nb += 1
        for src, q in (('cap', qa), ('vgp', qb)):
            x, t, N, lx, ns, no = batch(q); keep = t[:, 0] >= 0; w = (N - torch.logsumexp(N.flatten(1), 1)[:, None, None]).exp()
            if e == 3: con['contrast_' + src] += ((w - w.transpose(1, 2)).abs().sum((1, 2)) / 2).mean().item(); con['nb3'] += .5
            for k in [z for z in arms[2:] if z[0][:3] == src]:
                z = k[0][3:]; dl = torch.zeros_like(N)
                if z != 'w': h = H[k].eta(x, t); dl = dl + h[:, :, None] - h[:, None]
                if z: dl = dl + (H[k].word(ns, t) - H[k].word(no, t))[:, None, None]
                l = -(torch.logsumexp((N + F.logsigmoid(dl)).flatten(1), 1) - torch.logsumexp(N.flatten(1), 1))[keep].mean(); O[k].zero_grad(); l.backward(); O[k].step()
                if e == 3: con['loss_' + k[0]] += l.item()
nb = con.pop('nb3')
print({k: round(v / nb, 3) for k, v in con.items()}, flush=True)
for k in [z for z in arms if z[0][3:] != 'w']:
    H[k].eval()
    with torch.no_grad(): h = H[k].eta(XT, tk); rep('_'.join(k), h[:, 0] - h[:, 1])
json.dump(res, open(f'out/gg/probe/roleid_ptr_s{SEED}.json', 'w'), indent=1); print('DONE')
