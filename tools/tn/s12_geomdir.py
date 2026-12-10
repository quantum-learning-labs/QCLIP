"""Step 11b probe: can geometry ALONE (no object classes) tell subject from object, given the predicate? If yes, a noun-blind relation
head can learn role-based relations (subject above object for 'riding') from ordinary data, and they transfer to reversed scenes.
Direction task as s11 D (each PSG edge gives (s,o)->1 and (o,s)->0), inputs: predicate + {geometry | geometry + crops}, no classes.
Also: per-predicate accuracy (top 15 predicates) and the 'nouns-ambiguous' edges (same class, or class pair seen in both orders).
  PYTHONPATH=. python tools/tn/s12_geomdir.py <out.json>"""
import sys, json, random, collections
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from modules.utils.general import load_pkl
torch.manual_seed(0); random.seed(0); dev = 'cuda'
G = torch.load('data/psg/graphs.pt'); crops = F.normalize(torch.load('data/psg/crops_b32.pt').float(), dim=-1)
row_of = {int(c): i for i, c in enumerate(G['coco_id'].tolist())}
start = G['obj_start'].tolist(); cls = G['obj_cls'].long(); box = G['obj_box'].float(); P = G['predicate_names']; NP = len(P)
tr = load_pkl('data/psg/splits/train_negs_psg.pkl'); te = load_pkl('data/psg/splits/validation_psg.pkl')
def rows(df): return sorted({row_of[int(Path(str(f)).stem)] for f in df['file_name'] if int(Path(str(f)).stem) in row_of})
Rtr, Rte = rows(tr), rows(te); random.shuffle(Rtr); k = len(Rtr) // 10; Rdev, Rtr = set(Rtr[:k]), set(Rtr[k:]); Rte = set(Rte)
def geom(a, b):
    wa, ha = (a[:, 2] - a[:, 0]).clamp(min=1), (a[:, 3] - a[:, 1]).clamp(min=1); wb, hb = (b[:, 2] - b[:, 0]).clamp(min=1), (b[:, 3] - b[:, 1]).clamp(min=1)
    dx = ((b[:, 0] + b[:, 2]) - (a[:, 0] + a[:, 2])) / 2; dy = ((b[:, 1] + b[:, 3]) - (a[:, 1] + a[:, 3])) / 2
    ix = ((torch.min(a[:, 2], b[:, 2]) - torch.max(a[:, 0], b[:, 0])).clamp(min=0) * (torch.min(a[:, 3], b[:, 3]) - torch.max(a[:, 1], b[:, 1])).clamp(min=0))
    iou = ix / (wa * ha + wb * hb - ix)
    return torch.stack([dx / wa, dy / ha, dx / wb, dy / hb, torch.log(wb / wa), torch.log(hb / ha), iou, ix / (wa * ha), ix / (wb * hb)], 1).clamp(-10, 10)
E = {n: [] for n in ('tr', 'dev', 'te')}
for r in range(len(start) - 1):
    sp = 'tr' if r in Rtr else 'dev' if r in Rdev else 'te' if r in Rte else None
    if sp is None: continue
    for s, o, p in G['rel'][r]: E[sp].append((start[r] + int(s), start[r] + int(o), int(p)))
E = {n: torch.tensor(v) for n, v in E.items()}
seen = collections.Counter((int(cls[s]), int(cls[o]), int(p)) for s, o, p in E['tr'].tolist())
def dd(sp, mode):
    s, o, p = E[sp][:, 0], E[sp][:, 1], E[sp][:, 2]; a, b = torch.cat([s, o]), torch.cat([o, s]); pp = torch.cat([p, p])
    y = torch.cat([torch.ones_like(s), torch.zeros_like(s)]); g = geom(box[a], box[b])
    x = g if mode == 'geom' else torch.cat([g, crops[a], crops[b]], 1)
    return pp, x, y
class M(nn.Module):
    def __init__(self, d):
        super().__init__(); self.ep = nn.Embedding(NP, 64)
        self.net = nn.Sequential(nn.Linear(64 + d, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 2))
    def forward(self, p, x): return self.net(torch.cat([self.ep(p), x], 1))
res = {}
amb = torch.tensor([(int(cls[s]) == int(cls[o])) or seen[(int(cls[o]), int(cls[s]), int(p))] > 0 for s, o, p in E['te'].tolist()])
pte = E['te'][:, 2]; top = [p for p, _ in collections.Counter(pte.tolist()).most_common(15)]
for mode in ('geom', 'geom+crops'):
    D = {sp: [t.to(dev) for t in dd(sp, mode)] for sp in E}; m = M(D['tr'][1].shape[1]).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    best, keep = 1e9, None
    for ep in range(30):
        m.train(); p, x, y = D['tr']; perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), 4096):
            j = perm[i:i + 4096]; loss = F.cross_entropy(m(p[j], x[j]), y[j]); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            dce = F.cross_entropy(m(*D['dev'][:2]), D['dev'][2]).item()
            if dce < best: best = dce; keep = m(*D['te'][:2]).argmax(1).cpu()
    y = D['te'][2].cpu(); ok = (keep == y).float(); n = len(pte); okp = (ok[:n] + ok[n:]) / 2   # per edge, both orders
    r = {'acc': ok.mean().item(), 'amb_acc': okp[amb].mean().item(), 'unamb_acc': okp[~amb].mean().item(), 'dev_ce': best,
         'per_predicate': {P[q]: {'acc': okp[pte == q].mean().item(), 'n': int((pte == q).sum())} for q in top}}
    res[mode] = r; print(mode, json.dumps(r), flush=True)
res['ambiguous_frac'] = amb.float().mean().item()
json.dump(res, open(sys.argv[1], 'w'), indent=1)
