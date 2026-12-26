"""What raises COCO retrieval when word order plays no part?  Same photo vectors (whole photo, B/32 + B/16 pass), same parsed words as the word list of bow3.py; one change at a time.
  describe   independent words, trained to describe the photo:  -log p(words | photo)                                           (= bow3's word list)
  tell       the same scorer trained to tell photos apart:      in-batch InfoNCE on the same sum over words (other photos of the batch, no made-up captions)
  mix        half of each
  set        any function of the SET of words (sum of word vectors -> small net -> one vector), trained to tell apart
Chosen epoch and score normaliser: 1,000 val photos.   arr_obj.py <seeds>  -> out/gg/arr/obj.json"""
import os, sys, json, math, random, time, torch, torch.nn as nn, torch.nn.functional as F
SEEDS = [int(x) for x in sys.argv[1].split(',')]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.argv = ['dials.py', 'none']; import dials as X
src = open(os.path.join(here, 'bow2.py')).read(); B = {'__name__': 'bow2', '__file__': os.path.join(here, 'bow2.py')}; exec(compile(src[:src.index('# ---------------- bow head')], 'bow2_prefix', 'exec'), B)
data = X.Data(['g2', 'gd']); dev = X.dev; pack, unit, V, trS, trI = (B[k] for k in ('pack', 'unit', 'V', 'trS', 'trI')); GL = B['X_']['both'].to(dev); say = B['say']; OUT = 'out/gg/arr/'
inp = lambda where, rows: torch.cat([unit(data.S[where]['g2']['glob'][rows]), unit(data.S[where]['gd']['glob'][rows])], -1).to(dev)
Ctr = [c.to(dev) for c in pack(trS)]; sets = {k: (inp(v[0], v[1]), [c.to(dev) for c in pack(v[2])], v[4]) for k, v in data.sets.items() if k in ('val', 'test')}; bank = inp('bank', torch.arange(1000)); NV = [len(V[k]) for k in 'nmt']
by = {}; [by.setdefault(r, []).append(j) for j, r in enumerate(trI.tolist())]; imgs = torch.tensor(sorted(by), device=dev); tab = torch.tensor([(by[int(r)] * 5)[:5] for r in imgs.tolist()], device=dev); say('ready', len(imgs))
def bags(C, ix):            # word counts [B, V] of each head
    o = []
    for h in range(3): c = C[h][ix]; z = torch.zeros(len(ix), NV[h] + 1, device=dev); z.scatter_add_(1, torch.where(c < 0, NV[h], c), torch.ones_like(c, dtype=torch.float)); o.append(z[:, :-1])
    return o
class Words(nn.Module):
    """score = sum over words of a(word, photo)"""
    def __init__(s, w): super().__init__(); s.f = nn.Sequential(nn.Linear(GL.shape[1], w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, w), nn.GELU()); s.h = nn.ModuleList([nn.Linear(w, n) for n in NV]); s.ls = nn.Parameter(torch.zeros(())); s.cb = nn.ParameterList([nn.Parameter(torch.zeros(n)) for n in NV]); [nn.init.zeros_(l.weight) for l in s.h]; [l.bias.data.copy_(V[k].logp0) for k, l in zip('nmt', s.h)]
    def score(s, g, bag): z = s.f(g); return sum(F.log_softmax(l(z), -1) @ b.t() for l, b in zip(s.h, bag))
    def bias(s, bag): return sum(b @ c for b, c in zip(bag, s.cb))
class Set(nn.Module):
    """score = <photo vector, vector of the set of words>"""
    def __init__(s, w, d=512): super().__init__(); s.f = nn.Sequential(nn.Linear(GL.shape[1], w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, d)); s.r = nn.Linear(GL.shape[1], d); s.e = nn.ModuleList([nn.Linear(n, 1024, bias=False) for n in NV]); s.g = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, w), nn.GELU(), nn.Dropout(.1), nn.Linear(w, d)); s.q = nn.Linear(1024, d); s.ls = nn.Parameter(torch.tensor(math.log(20.)))
    def score(s, g, bag): t = sum(l(b) for l, b in zip(s.e, bag)); t = F.normalize(s.g(t) + s.q(t), dim=-1); return s.ls.exp().clamp(max=100) * F.normalize(s.f(g) + s.r(g), dim=-1) @ t.t()
    def bias(s, bag): return 0.
@torch.no_grad()
def full(m, g, C): return torch.cat([m.score(g, bags(C, ix)) for ix in torch.arange(len(C[0]), device=dev).split(4096)], 1)
def evaluate(m, k):
    """raw score and score minus its mean over 1,000 bank photos (log-mean-exp), as everywhere in the project"""
    g, C, ci = sets[k]; L, b = full(m, g, C), full(m, bank, C); return {'raw': X.recalls(X.ranks(L, L, ci)), 'pmi': X.recalls(X.ranks(P := L - X.Bo.lme(b)[None], P, ci))}
def train(kind, width, seed, steps=6000, BS=1024):
    torch.manual_seed(seed); m = (Set if kind == 'set' else Words)(width).to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05 if kind == 'set' else 1e-4); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * .5 * (1 + math.cos(math.pi * i / steps))); best = (-1, None, None); lab = torch.arange(BS, device=dev); mix = dict(describe=0., mix=.5, tell=1., set=1.)[kind]
    for i in range(steps):
        r = torch.randint(len(imgs), (BS,), device=dev); r = torch.randperm(len(imgs), device=dev)[:BS]; bag = bags(Ctr, tab[r, torch.randint(5, (BS,), device=dev)]); S = m.score(GL[imgs[r]], bag); l = 0.
        if mix < 1: l = l - (1 - mix) * S.diag().mean() / 8
        if mix > 0: Z = S * (m.ls.exp() if kind != 'set' else 1.); l = l + mix * (F.cross_entropy(Z.t(), lab) + F.cross_entropy(Z + (m.bias(bag)[None] if kind != 'set' else 0.), lab)) / 2
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if (i + 1) % 500 == 0:
            m.eval(); v = evaluate(m, 'val'); n = max(v, key=lambda k: sum(v[k])); m.train()
            if sum(v[n]) > best[0]: best = (sum(v[n]), n, {k: z.detach().clone() for k, z in m.state_dict().items()}, i + 1)
    m.load_state_dict(best[2]); m.eval(); t = evaluate(m, 'test')[best[1]]; say(f'{kind:9s} width {width} seed {seed}: val {best[0]:.1f} at step {best[3]} ({best[1]})  TEST rsum {sum(t):.1f}  photo for caption {sum(t[:3]):.1f}  caption for photo {sum(t[3:]):.1f}'); return dict(rsum=sum(t), R=t, val=best[0], norm=best[1], step=best[3])
R = {}
for width in (512, 2048):
    for kind in ('describe', 'mix', 'tell', 'set'): R[f'{kind} {width}'] = [train(kind, width, s) for s in SEEDS]; r = torch.tensor([x['rsum'] for x in R[f'{kind} {width}']]); print(f'== {kind} {width}: {r.mean():.1f} +- {r.std() if len(r) > 1 else 0:.1f}  val {sum(x["val"] for x in R[f"{kind} {width}"]) / len(r):.1f}', flush=True); json.dump(R, open(OUT + 'obj.json', 'w'), indent=1)
print('OBJ DONE')
