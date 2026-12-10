"""Step 11 go/no-go probe: how much relation information do the IMAGES add beyond the nouns? Small trained classifiers on PSG train
images, scored on held-out coco_psg test images (dev = 10% of train images for epoch selection).
  A  image predicate (56): class pair  vs  + box geometry  vs  + geometry + CLIP crops (subject, object)
  D  image direction (is the first object the subject?), given the predicate: same three inputs; also on 'ambiguous' edges
     (same class, or the class pair occurs in both orders with this predicate in train)
  B  caption relation word (top 300): noun pair  vs  noun pair + whole-image CLIP vector
  C  caption direction (is the first noun the subject?), given the relation word: same two inputs
Gain = cross-entropy drop (nats) and accuracy gain from adding image features.
  PYTHONPATH=. python tools/tn/s11_relprobe.py <out.json>"""
import sys, json, math, random, collections
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from modules.utils.general import load_pkl
from modules.models.fusion.caption_graph import caption_graph
torch.manual_seed(0); random.seed(0); dev = 'cuda'
G = torch.load('data/psg/graphs.pt'); crops = torch.load('data/psg/crops_b32.pt').float()
crops = F.normalize(crops, dim=-1); glob = F.normalize(G['glob'].float(), dim=-1)
row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
start = G['obj_start'].tolist(); cls = G['obj_cls'].long(); box = G['obj_box'].float(); NC, NP = len(G['class_names']), len(G['predicate_names'])
tr = load_pkl('data/psg/splits/train_negs_psg.pkl'); te = load_pkl('data/psg/splits/validation_psg.pkl')
def rows(df): return sorted({row_of[int(Path(str(f)).stem)] for f in df['file_name'] if int(Path(str(f)).stem) in row_of})
Rtr, Rte = rows(tr), rows(te); random.shuffle(Rtr); k = len(Rtr) // 10; Rdev, Rtr = set(Rtr[:k]), set(Rtr[k:]); Rte = set(Rte)

def geom(a, b):   # [*, 4] boxes -> [*, 9] translation/scale-invariant relative geometry of b w.r.t. a
    wa, ha = (a[:, 2] - a[:, 0]).clamp(min=1), (a[:, 3] - a[:, 1]).clamp(min=1); wb, hb = (b[:, 2] - b[:, 0]).clamp(min=1), (b[:, 3] - b[:, 1]).clamp(min=1)
    dx = ((b[:, 0] + b[:, 2]) - (a[:, 0] + a[:, 2])) / 2; dy = ((b[:, 1] + b[:, 3]) - (a[:, 1] + a[:, 3])) / 2
    ix = ((torch.min(a[:, 2], b[:, 2]) - torch.max(a[:, 0], b[:, 0])).clamp(min=0) * (torch.min(a[:, 3], b[:, 3]) - torch.max(a[:, 1], b[:, 1])).clamp(min=0))
    iou = ix / (wa * ha + wb * hb - ix)
    return torch.stack([dx / wa, dy / ha, dx / wb, dy / hb, torch.log(wb / wa), torch.log(hb / ha), iou, ix / (wa * ha), ix / (wb * hb)], 1).clamp(-10, 10)

# ---- image edges: (row, global subject idx, global object idx, predicate)
E = {n: [] for n in ('tr', 'dev', 'te')}
for r in range(len(start) - 1):
    sp = 'tr' if r in Rtr else 'dev' if r in Rdev else 'te' if r in Rte else None
    if sp is None: continue
    for s, o, p in G['rel'][r]: E[sp].append((start[r] + int(s), start[r] + int(o), int(p)))
E = {n: torch.tensor(v) for n, v in E.items()}
both = collections.Counter((int(cls[s]), int(cls[o]), int(p)) for s, o, p in E['tr'].tolist())

class Probe(nn.Module):
    def __init__(self, n_a, n_b, n_cond, d_cont, n_out, h=512):
        super().__init__(); self.ea, self.eb = nn.Embedding(n_a, 128), nn.Embedding(n_b, 128)
        self.ec = nn.Embedding(n_cond, 64) if n_cond else None
        self.net = nn.Sequential(nn.Linear(256 + (64 if n_cond else 0) + d_cont, h), nn.GELU(), nn.Dropout(.1), nn.Linear(h, h), nn.GELU(), nn.Linear(h, n_out))
    def forward(self, a, b, c, x):
        z = [self.ea(a), self.eb(b)] + ([self.ec(c)] if self.ec is not None else []) + ([x] if x is not None and x.shape[1] else [])
        return self.net(torch.cat(z, 1))
def fit(data, n_a, n_b, n_cond, n_out, epochs=30, bs=4096):
    """data: split -> (a, b, c, x, y); returns test {ce, acc} at the best dev epoch, and per-item test log-probs."""
    d_cont = data['tr'][3].shape[1] if data['tr'][3] is not None else 0
    m = Probe(n_a, n_b, n_cond, d_cont, n_out).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    D = {k: [t.to(dev) if t is not None else None for t in v] for k, v in data.items()}
    def ev(sp):
        m.eval(); a, b, c, x, y = D[sp]; out = []
        with torch.no_grad():
            for i in range(0, len(y), 16384):
                out.append(F.log_softmax(m(a[i:i + bs * 4], b[i:i + bs * 4], c[i:i + bs * 4] if c is not None else None, x[i:i + bs * 4] if x is not None else None), -1))
        lp = torch.cat(out); return lp
    best, keep = 1e9, None
    for ep in range(epochs):
        m.train(); a, b, c, x, y = D['tr']; perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), bs):
            j = perm[i:i + bs]; loss = F.cross_entropy(m(a[j], b[j], c[j] if c is not None else None, x[j] if x is not None else None), y[j])
            opt.zero_grad(); loss.backward(); opt.step()
        lp = ev('dev'); dce = F.nll_loss(lp, D['dev'][4]).item()
        if dce < best: best = dce; keep = ev('te')
    y = D['te'][4]; return {'ce': F.nll_loss(keep, y).item(), 'acc': (keep.argmax(1) == y).float().mean().item(), 'dev_ce': best}, keep.gather(1, y[:, None])[:, 0], keep
def feats(sp, mode, s, o):
    if mode == 'nouns': return None
    g = geom(box[s], box[o])
    return g if mode == 'geom' else torch.cat([g, crops[s], crops[o]], 1)

res = {'n_edges': {k: len(v) for k, v in E.items()}}
# A: predicate
res['A_predicate'] = {}
for mode in ('nouns', 'geom', 'geom+crops'):
    data = {sp: (cls[E[sp][:, 0]], cls[E[sp][:, 1]], None, feats(sp, mode, E[sp][:, 0], E[sp][:, 1]), E[sp][:, 2]) for sp in E}
    r, _, _ = fit(data, NC, NC, 0, NP); res['A_predicate'][mode] = r; print('A', mode, r, flush=True)
# D: direction given predicate; each edge gives (s,o)->1 and (o,s)->0 [cross-entropy over 2 classes]
def dir_data(sp):
    s, o, p = E[sp][:, 0], E[sp][:, 1], E[sp][:, 2]
    a = torch.cat([s, o]); b = torch.cat([o, s]); y = torch.cat([torch.ones_like(s), torch.zeros_like(s)])
    return a, b, torch.cat([p, p]), y
amb = torch.tensor([(int(cls[s]) == int(cls[o])) or (both[(int(cls[o]), int(cls[s]), int(p))] > 0) for s, o, p in E['te'].tolist()])
amb2 = torch.cat([amb, amb]).to(dev)
res['D_direction'] = {'ambiguous_frac': amb.float().mean().item()}
for mode in ('nouns', 'geom', 'geom+crops'):
    data = {}
    for sp in E:
        a, b, p, y = dir_data(sp); data[sp] = (cls[a], cls[b], p, feats(sp, mode, a, b), y)
    r, lpy, lp = fit(data, NC, NC, NP, 2); yy = data['te'][4].to(dev)
    r['amb_ce'] = (-lpy[amb2]).mean().item(); r['amb_acc'] = (lp.argmax(1) == yy)[amb2].float().mean().item()
    res['D_direction'][mode] = r; print('D', mode, r, flush=True)

# ---- captions
def ctrip(df, R):
    out = []
    for f, ds in zip(df['file_name'], df['captions_diagram']):
        cid = int(Path(str(f)).stem)
        if cid not in row_of or row_of[cid] not in R: continue
        for d in (ds if ds and isinstance(ds[0], (list, tuple)) and ds[0] and isinstance(ds[0][0], (list, tuple)) else [ds]):
            nouns, trip = caption_graph(d)
            for a, w, b in trip: out.append((row_of[cid], nouns[a][1].lower(), w.lower(), nouns[b][1].lower()))
    return out
C = {'tr': ctrip(tr, Rtr), 'dev': ctrip(tr, Rdev), 'te': ctrip(te, Rte)}
rel_v = [w for w, _ in collections.Counter(t[2] for t in C['tr']).most_common(300)]; RV = {w: i for i, w in enumerate(rel_v)}
nv = [w for w, _ in collections.Counter(x for t in C['tr'] for x in (t[1], t[3])).most_common(3000)]; NV = {w: i + 1 for i, w in enumerate(nv)}
def ctensor(sp):
    T = [t for t in C[sp] if t[2] in RV]
    return (torch.tensor([NV.get(t[1], 0) for t in T]), torch.tensor([RV[t[2]] for t in T]), torch.tensor([NV.get(t[3], 0) for t in T]), torch.tensor([t[0] for t in T]))
CT = {sp: ctensor(sp) for sp in C}
res['caption_cover_top300'] = {sp: len(CT[sp][1]) / max(len(C[sp]), 1) for sp in C}
res['B_relation_word'] = {}
for mode in ('nouns', 'nouns+image'):
    data = {sp: (CT[sp][0], CT[sp][2], None, glob[CT[sp][3]] if mode != 'nouns' else None, CT[sp][1]) for sp in C}
    r, _, _ = fit(data, len(nv) + 1, len(nv) + 1, 0, len(rel_v)); res['B_relation_word'][mode] = r; print('B', mode, r, flush=True)
res['C_caption_direction'] = {}
for mode in ('nouns', 'nouns+image'):
    data = {}
    for sp in C:
        s, r_, o, row = CT[sp]
        a, b = torch.cat([s, o]), torch.cat([o, s]); y = torch.cat([torch.ones_like(s), torch.zeros_like(s)]); rr = torch.cat([r_, r_]); g = glob[torch.cat([row, row])]
        data[sp] = (a, b, rr, g if mode != 'nouns' else None, y)
    samec = (CT['te'][0] == CT['te'][2]); 
    r, lpy, lp = fit(data, len(nv) + 1, len(nv) + 1, len(rel_v), 2)
    res['C_caption_direction'][mode] = r; print('C', mode, r, flush=True)
json.dump(res, open(sys.argv[1], 'w'), indent=1); print(json.dumps(res))
