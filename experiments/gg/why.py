"""Why do crops help retrieval and photo-pass regions help attributes?  Existing features and models only.
 1) linear probes on true boxes, trained on one half of the photos and tested on the other: own name | own attribute | the PARTNER's name (leak: what a region state says about the other object), encoder and layer held fixed for B/16 sep vs roi
 2) bits about the photo carried by each word type: log2 p(words | its photo) - log2 mean over 300 other photos, COCO val captions; with and without the whole-photo site"""
import sys, os, json, random, collections, pickle, math, torch, torch.nn as nn, torch.nn.functional as F
sys.argv = ['board.py', 'none']; sys.path.insert(0, os.path.dirname(__file__)); import board as Bo, gg as G; dev = 'cuda'; O = 'out/gg/probe/'; R = {}
P = torch.load(O + 'data.pt', weights_only=False); X = torch.load(O + 'joint.pt', weights_only=False); bx = X['bx']; ix = torch.tensor(bx); pos = {b: k for k, b in enumerate(bx)}; nm, img = {}, {}
for a, b, p, s, o, i in P['rel']: nm[a] = s; nm[b] = o; img[a] = img[b] = i
at = {}
for r in P['att']:
    if r[0] in pos and r[1]: at.setdefault(pos[r[0]], list(r[1]))
im = sorted({img[b] for b in bx}); random.Random(0).shuffle(im); h = set(im[:len(im) // 2]); half = torch.tensor([img[b] in h for b in bx]); cn = collections.Counter(nm[b] for b in bx); VN = {w: k for k, (w, _) in enumerate(cn.most_common(400))}; ca = collections.Counter(w for v in at.values() for w in v[:1]); VA = {w: k for k, (w, _) in enumerate(ca.most_common(100))}
yn = torch.tensor([VN.get(nm[b], -1) for b in bx]); ya = torch.full((len(bx),), -1)
for k, v in at.items(): ya[k] = VA.get(v[0], -1)
rng = random.Random(0); pr = collections.defaultdict(list); [(pr[pos[a]].append(pos[b]), pr[pos[b]].append(pos[a])) for _, a, b in X['pairs']]; yp = torch.full((len(bx),), -1); q = torch.zeros(len(bx), dtype=torch.long)
for k, v in pr.items(): q[k] = rng.choice(v); yp[k] = yn[q[k]]
g = P['G'][ix]; lo, hi = g[:, :2] - g[:, 2:4] / 2, g[:, :2] + g[:, 2:4] / 2; inter = (torch.minimum(hi, hi[q]) - torch.maximum(lo, lo[q])).clamp(min=0).prod(1); inside = inter / (g[q, 2] * g[q, 3]).clamp(min=1e-9)
FE = {'own name only (words)': F.one_hot(yn.clamp(min=0), 400).float() * (yn >= 0)[:, None], 'B/32 crop, output layer (now)': P['X'][ix].float(), 'B/16 crop, patch layer': X['sep'].float(), 'B/16 photo 224, patch layer': X['roi'].float(), 'B/16 photo 448, patch layer': X['roi448'].float()}
def probe(x, y, K, m0):
    ok = torch.zeros(len(y)); hit = (y >= 0) & (yn >= 0) if m0 else y >= 0
    for f in (True, False):
        tr, te = hit & (half == f), hit & (half != f); a = x[tr]; mu, sd = a.mean(0), a.std(0) + 1e-3; a = ((a - mu) / sd).to(dev); b = ((x[te] - mu) / sd).to(dev); t = y[tr].to(dev); torch.manual_seed(0); m = nn.Linear(x.shape[1], K).to(dev); o = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
        for e in range(8):
            for i in torch.randperm(len(t), device=dev).split(1024): l = F.cross_entropy(m(a[i]), t[i], label_smoothing=.1); o.zero_grad(); l.backward(); o.step()
        with torch.no_grad(): ok[te] = (m(b).argmax(-1).cpu() == y[te]).float()
    return ok, hit
for n, x in FE.items():
    r = {}; o, m = probe(x, yn, 400, 0); r['own name'] = o[m].mean().item(); o, m = probe(x, ya, 100, 1); r['own attribute'] = o[m].mean().item(); o, m = probe(x, yp, 400, 1); r["partner's name"] = o[m].mean().item(); r['.. partner inside the box'] = o[m & (inside > .8)].mean().item(); r['.. partner outside'] = o[m & (inside < .05)].mean().item(); R[n] = r; print(f'{n:32s}', {k: round(v, 3) for k, v in r.items()}, flush=True)
# --- 2
D = 'data/'; st = pickle.load(open(G.ST, 'rb')); V = Bo.vocab(st); B = torch.load(Bo.OUT + 'bank.pt', weights_only=False); Bg = torch.load(Bo.OUT + 'bank_grid.pt', weights_only=False); caps = [(k, s) for k, (ss, _, _) in enumerate(B['val_caps']) for s in ss[:2]]; own = torch.tensor([k for k, _ in caps]); S = [s for _, s in caps]
cut = {'nouns': [dict(s, mods=[[] for _ in s['nouns']], frames=[]) for s in S], '+ attributes': [dict(s, frames=[]) for s in S], '+ relations': S}; C = {k: G.encode_all(v, V) for k, v in cut.items()}; nw = (sum(len(s['nouns']) for s in S) / len(S), sum(len(m) for s in S for m in s['mods']) / len(S), sum(len(s['frames']) for s in S) / len(S)); print('per caption: nouns %.2f attributes %.2f relations %.2f' % nw)
for run in ('g2', 'hc', 'gd', 'hd'):
    for wh in (True, False):
        z = []
        for s in (0, 1):
            m = Bo.load(f'{run}_e30d64_s{s}', V); m.noglobal = not wh; Sx = Bg if m.grid else B; prev = 0
            for k in C: t = Bo.ll(m, Sx, C[k], 1000 + own, 256); b = Bo.lme(Bo.cross(m, Sx, torch.arange(300), C[k])).cpu(); v = ((t - b) / math.log(2)).mean().item(); z.append(v - prev); prev = v
        z = torch.tensor(z).view(2, 3).mean(0); R[f'{run} {"all sites" if wh else "boxes only"}'] = z.tolist(); print(f'{run} {"all sites     " if wh else "no whole photo"} bits about the photo: nouns {z[0]:.2f}  attributes {z[1]:.2f}  relations {z[2]:.2f}  total {z.sum():.2f}', flush=True)
json.dump(R, open(O + 'why.json', 'w'), indent=1); print('WHY DONE')
