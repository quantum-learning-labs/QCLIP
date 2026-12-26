"""Does a strong learned scorer need word order for COCO retrieval?  Contrastive adapter on frozen CLIP B/32 (ctrl.py's recipe), trained AND tested on captions with their words in random order, against the same tokens in normal order.
Also the test-only shuffle of the literature (trained on normal order, tested on shuffled).   -> out/gg/arr/adp.json"""
import os, re, sys, json, random, collections, math, time, torch, torch.nn as nn, torch.nn.functional as F
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ctrl.py')).read(); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); C = {'__name__': 'ctrl', '__file__': os.path.abspath(__file__)}
exec(compile(src[:src.index('# ---------------- evaluation sets')], 'ctrl_a', 'exec'), C); a = src.index('# ---------------- evaluation sets'); b = src.index("lme = lambda L"); exec(compile(src[a:b], 'ctrl_b', 'exec'), C)
G, dev, say, ctext, sets, GL, trT, trI, rec, OUT = (C[k] for k in ('G', 'dev', 'say', 'ctext', 'sets', 'GL', 'trT', 'trI', 'rec', 'OUT')); OUT = 'out/gg/arr/'
toks = lambda t: re.sub(r'[^\w\s]', ' ', str(t).lower()).split()
def order(ts, kind, seed):
    r = random.Random(seed); o = []
    for t in ts:
        w = toks(t)
        if kind == 'shuffled': r.shuffle(w)
        o.append(' '.join(w) or 'a')
    return o
keep = [j for j, t in enumerate(trT) if t is not None]; Itr = trI[keep]; raw = [trT[j] for j in keep]; KIND = ('normal', 'shuffled'); Ttr, TXT = {}, {}
for k in KIND: Ttr[k] = ctext(order(raw, k, 1)).half(); TXT[k] = {s: ctext(order(v[2][1], k, 2)) for s, v in sets.items()}; say('encoded', k, len(raw))
img = {s: F.normalize(v[0]['glob'][v[1]].float(), dim=-1).to(dev) for s, v in sets.items()}; ci = {s: v[2][2] for s, v in sets.items()}; GLd = GL.to(dev); by = collections.defaultdict(list); [by[r].append(j) for j, r in enumerate(Itr.tolist())]; imgs = torch.tensor(sorted(by)); L5 = min(5, min(len(v) for v in by.values())); tab = torch.tensor([(by[int(r)] * 5)[:5] for r in imgs], device=dev); imgs = imgs.to(dev)
class Adp(nn.Module):
    def __init__(s, wide):
        super().__init__(); f = lambda: nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Dropout(.1), nn.Linear(2048, 512)) if wide else nn.Linear(512, 512); s.i, s.t = f(), f(); s.ls = nn.Parameter(torch.tensor(math.log(100.)))
        for l in (s.i, s.t): l = l[-1] if wide else l; nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
    def img(s, x): return F.normalize(x + s.i(x), dim=-1)
    def txt(s, x): return F.normalize(x + s.t(x), dim=-1)
score = lambda m, s, k: rec(100 * (m.img(img[s]) if m else img[s]) @ (m.txt(TXT[k][s]) if m else TXT[k][s]).t(), ci[s]); R = {}
with torch.no_grad():
    for k in KIND: R[f'CLIP untouched | {k}'] = [score(None, 'test', k)]; say('CLIP untouched', k, R[f'CLIP untouched | {k}'])
for wide in (False, True):
    for k in KIND:
        for seed in range(3):
            torch.manual_seed(seed); m = Adp(wide).to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4 if not wide else 1e-2); best = (-1, None); EP = 15; steps = EP * (len(imgs) // 1024 + 1); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            for e in range(EP):
                m.train()
                for ix in torch.randperm(len(imgs), device=dev).split(1024):
                    cj = tab[ix, torch.randint(5, (len(ix),), device=dev)]; x, y = m.img(GLd[imgs[ix]]), m.txt(Ttr[k][cj].float()); lo = m.ls.exp().clamp(max=100) * x @ y.t(); lab = torch.arange(len(ix), device=dev); l = (F.cross_entropy(lo, lab) + F.cross_entropy(lo.t(), lab)) / 2; opt.zero_grad(); l.backward(); opt.step(); sch.step()
                m.eval()
                with torch.no_grad(): v = score(m, 'val', k)['rsum']
                if v > best[0]: best = (v, {q: z.clone() for q, z in m.state_dict().items()})
            m.load_state_dict(best[1]); m.eval(); w = 'wide' if wide else 'linear'
            with torch.no_grad():
                for t in KIND: R.setdefault(f'adapter {w}, trained {k} | {t}', []).append(score(m, 'test', t))
            say(w, 'trained on', k, 'seed', seed, 'val', best[0], {t: R[f'adapter {w}, trained {k} | {t}'][-1]['rsum'] for t in KIND})
for k, v in R.items(): r = torch.tensor([x['rsum'] for x in v]); print(f'{k:48s} rsum {r.mean():.1f} +- {r.std().item() if len(r) > 1 else 0:.1f}   {torch.tensor([x["R"] for x in v]).mean(0).tolist()}')
json.dump(R, open(OUT + 'adp.json', 'w'), indent=1); print('ADP DONE')
