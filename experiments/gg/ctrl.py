"""Retrieval control: does GG's structure add anything beyond what any COCO-trained head on frozen CLIP adds?
Controls, trained on the same COCO train captions (ARO-overlap images excluded, as in gg.py), frozen CLIP ViT-B/32 inputs:
  bow  matched objective: log p(c|i) = sum over the caption's GG tokens (nouns, modifiers, predicate tokens) of log softmax(head(CLIP image)); no sites, no structure. Scored by PMI like GG.
  adp  standard contrastive adapter: residual linear maps on CLIP image and text vectors, symmetric InfoNCE with in-batch negatives (no constructed negatives).
Evaluation exactly as board.py coco: COCO5k 5000 images / 24,499 captions; every weight (CLIP calibration, fusion weights) picked on 1,000 val-holdout images; rsum.
  ctrl.py <gg runs...>  -> out/gg/board/ctrl.json"""
import sys, os, json, pickle, collections, math, time, random, itertools, torch
import torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__)); import gg as G
D = G.D; OUT = 'out/gg/board/'; dev = 'cuda'; torch.manual_seed(0); random.seed(0); t0 = time.time()
say = lambda *x: print(*x, f'{time.time() - t0:.0f}s', flush=True)
st = pickle.load(open(G.ST, 'rb')); cn, cm, ct = collections.Counter(), collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss: cn.update(s['nouns']); cm.update(w for ms in s['mods'] for w in ms); ct.update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(cn, 3000), 'm': G.Vocab(cm, 2000), 't': G.Vocab(ct, 2000)}
import clip
cl, _ = clip.load('ViT-B/32', device=dev); cl.eval()
def ctext(xs):
    o = []
    with torch.no_grad():
        for i in range(0, len(xs), 1024): o.append(F.normalize(cl.encode_text(clip.tokenize([str(x) for x in xs[i:i + 1024]], truncate=True).to(dev)).float(), dim=-1))
    return torch.cat(o)
def toks(s): return [V['n'](w) for w in s['nouns']], [V['m'](w) for ms in s['mods'] for w in ms], [V['t'](t) for _, p, _ in s['frames'] for t in p.split()]
def pack(lst, L=12):
    """structs -> three padded index tensors [N, L] (-1 = pad)"""
    out = []
    for h in range(3):
        t = torch.full((len(lst), L), -1, dtype=torch.long)
        for i, s in enumerate(lst):
            x = toks(s)[h][:L]
            if x: t[i, :len(x)] = torch.tensor(x)
        out.append(t)
    return out
# ---------------- training data
tr_df = pickle.load(open(D + 'mscoco/processed/tn/train.pkl', 'rb')); va_df = pickle.load(open(D + 'mscoco/processed/tn/val_holdout.pkl', 'rb'))
excl = set(json.load(open('out/gg/aro_overlap_coco_ids.json'))); imtr = torch.load(D + 'react/img_coco_train2017.pt', weights_only=False)
GL = F.normalize(torch.load(D + 'react/graphs_train.pt', map_location='cpu', weights_only=False)['glob'].float(), dim=-1)
def rows(df, ss):
    S, T, I = [], [], []
    for iid, s5, raw in zip(df['image_id'], ss, df['captions']):
        if int(iid) in excl or int(iid) not in imtr: continue
        raw = list(raw); r = int(imtr[int(iid)])
        for j, s in enumerate(s5): S.append(s); T.append(raw[j] if len(raw) == len(s5) else None); I.append(r)
    return S, T, torch.tensor(I)
trS, trT, trI = rows(tr_df, st['train']); vaS, vaT, vaI = rows(va_df, st['val']); say('train captions', len(trS), 'val', len(vaS))
# ---------------- bow head
class Bow(nn.Module):
    def __init__(s, d=512):
        super().__init__(); s.f = nn.Sequential(nn.Linear(512, d), nn.GELU(), nn.Dropout(.1), nn.Linear(d, d), nn.GELU())
        s.h = nn.ModuleList([nn.Linear(d, len(V[k])) for k in 'nmt'])
        for k, l in zip('nmt', s.h): nn.init.zeros_(l.weight); l.bias.data = V[k].logp0.clone()
    def tables(s, g): z = s.f(g); return [F.log_softmax(l(z), -1) for l in s.h]          # per image: 3 x [I, V]
    def ll(s, T, C, io):
        return sum((T[h][io[:, None], C[h].clamp(min=0)] * (C[h] >= 0)).sum(1) for h in range(3))
REG = os.environ.get('BOWREG')                                   # word bag that also sees the region text (control D); global image only
def train_bow():
    if REG: rg = pickle.load(open('out/gg/reg/regions.pkl', 'rb')); RC = pack([x[1] for x in rg]); RI = torch.tensor([x[0] for x in rg]); say('region text', len(rg))
    m = Bow().to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); C = pack(trS); Cv = pack(vaS); best = (-1e9, None)
    def vll():
        m.eval(); o = 0.
        with torch.no_grad():
            for q in range(0, len(vaI), 8192):
                u, inv = torch.unique(vaI[q:q + 8192], return_inverse=True); T = m.tables(GL[u].to(dev)); o += m.ll(T, [c[q:q + 8192].to(dev) for c in Cv], inv.to(dev)).sum().item()
        m.train(); return o / len(vaI)
    for e in range(12):
        for idx in torch.randperm(len(trI)).split(2048):
            u, inv = torch.unique(trI[idx], return_inverse=True); T = m.tables(GL[u].to(dev)); l = -m.ll(T, [c[idx].to(dev) for c in C], inv.to(dev)).mean()
            if REG:
                k = torch.randint(len(RI), (2048,)); u, inv = torch.unique(RI[k], return_inverse=True); l = l - m.ll(m.tables(GL[u].to(dev)), [c[k].to(dev) for c in RC], inv.to(dev)).mean()
            opt.zero_grad(); l.backward(); opt.step()
        v = vll(); say('bow epoch', e, 'val_ll', round(v, 4))
        if v > best[0]: best = (v, {k: x.clone() for k, x in m.state_dict().items()})
    m.load_state_dict(best[1]); m.eval(); return m
# ---------------- contrastive adapter
class Adp(nn.Module):
    def __init__(s):
        super().__init__(); s.i = nn.Linear(512, 512); s.t = nn.Linear(512, 512); s.ls = nn.Parameter(torch.tensor(math.log(100.)))
        for l in (s.i, s.t): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
    def img(s, x): return F.normalize(x + s.i(x), dim=-1)
    def txt(s, x): return F.normalize(x + s.t(x), dim=-1)
# ---------------- evaluation sets (identical to board.py coco)
B = torch.load(OUT + 'bank.pt', weights_only=False); df = pickle.load(open(D + 'mscoco/processed/validation.pkl', 'rb'))
mm = {int(k): int(v) for k, v in torch.load(D + 'react/img_coco_val2017.pt', weights_only=False).items()}
Sev = G.sites(D + 'react/graphs_eval.pt', D + 'react/crops_eval.pt')
def flat(rws):
    cs, tx, ci = [], [], []
    for i, (ss, rr, nd) in enumerate(rws):
        if len(rr) != len(ss): rr = [None] * len(ss)
        for s, t in zip(ss, rr):
            if t is not None: cs.append(s); tx.append(t); ci.append(i)
    return cs, tx, torch.tensor(ci, device=dev)
sets = {'val': (B, torch.arange(1000, 2000), flat(B['val_caps'])),
        'test': (Sev, torch.tensor([mm[int(k)] for k in df['image_id']]), flat([(st['coco5k'][i], list(df['captions'].iloc[i]), 0) for i in range(len(df))]))}
gb = F.normalize(B['glob'][:1000].float(), dim=-1).to(dev)
def ranks(Sc, ci):
    n = len(ci); own = Sc[ci, torch.arange(n, device=dev)]; a = (Sc > own[None]).sum(0) + .5 * ((Sc == own[None]).sum(0) - 1)
    best = torch.full((len(Sc),), -1e30, device=dev).scatter_reduce_(0, ci, own, 'amax'); has = best > -1e29
    return a, (Sc > best[:, None]).sum(1).float()[has]
def rec(Sc, ci):
    a, b = ranks(Sc, ci); r = [(x < k).float().mean().item() * 100 for x in (a, b) for k in (1, 5, 10)]; return dict(R=[round(x, 1) for x in r], rsum=round(sum(r), 1))
lme = lambda L: torch.logsumexp(L, 0) - math.log(len(L))
M = {s: {} for s in sets}; TXT = {}
for s, (Sx, rws, (cs, tx, ci)) in sets.items():
    T = ctext(tx); TXT[s] = T; X = F.normalize(Sx['glob'][rws].float(), dim=-1).to(dev); raw, bank = 100 * X @ T.t(), 100 * gb @ T.t()
    M[s]['clip_raw'] = raw; M[s]['_bank'] = bank
grid = [(b, t) for b in (0, .25, .5, .75, 1.) for t in (.25, 1., 4.)]
cal = lambda s, k: M[s]['clip_raw'] - k[0] * (torch.logsumexp(M[s]['_bank'] * k[1], 0) - math.log(1000))[None] / k[1]
kb = max(grid, key=lambda k: rec(cal('val', k), sets['val'][2][2])['rsum'])
for s in sets: M[s]['clip'] = cal(s, kb); del M[s]['_bank']
say('clip calibration', kb)
# ---------------- train controls and score
bow = train_bow()
with torch.no_grad():
    Tb = bow.tables(gb)
    for s, (Sx, rws, (cs, tx, ci)) in sets.items():
        C = [c.to(dev) for c in pack(cs)]; X = F.normalize(Sx['glob'][rws].float(), dim=-1).to(dev); Ti = bow.tables(X)
        L = torch.stack([sum(Ti[h][j][C[h].clamp(min=0)].mul(C[h] >= 0).sum(1) for h in range(3)) for j in range(len(X))])
        Lb = torch.stack([sum(Tb[h][j][C[h].clamp(min=0)].mul(C[h] >= 0).sum(1) for h in range(3)) for j in range(len(gb))])
        M[s]['bow'] = L - lme(Lb)[None]
say('bow scored')
if REG:   # control D: retrieval with CLIP, text choice on the scoreboard sets (PMI against the same 1000-image bank)
    W = (0, .1, .2, .3, .5, .75, 1., 1.5, 2., 3.)
    def combo(names):
        best = (-1, None)
        for w in itertools.product(W, repeat=len(names)):
            if names[0] == 'clip' and w[0] == 0: continue
            v = rec(sum(x * M['val'][n] for x, n in zip(w, names)), sets['val'][2][2])['rsum']
            if v > best[0]: best = (v, w)
        t = rec(sum(x * M['test'][n] for x, n in zip(best[1], names)), sets['test'][2][2]); return dict(t, w=best[1], val=best[0])
    res = {'bow_alone': rec(M['test']['bow'], sets['test'][2][2]), 'clip+bow': combo(['clip', 'bow'])}; sys.argv = ['board.py', 'none']; import board
    for k, (I, p, n, _, _) in board.items(st).items():
        Ti = bow.tables(F.normalize(Sev['glob'].float(), dim=-1).to(dev)); I = torch.tensor(I, device=dev)
        def sc(x):
            C = [c.to(dev) for c in pack(x)]; lb = torch.stack([sum((Tb[h][j][C[h].clamp(min=0)] * (C[h] >= 0)).sum(1) for h in range(3)) for j in range(1000)]); return bow.ll(Ti, C, I) - lme(lb)
        d = (sc(p) - sc(n)).detach(); res[k] = round(((d > 0).float() + .5 * (d == 0).float()).mean().item(), 4)
    say(json.dumps(res)); json.dump(res, open(OUT + 'ctrl_bowreg.json', 'w'), indent=1); print('DONE'); sys.exit()
adp = Adp().to(dev); opt = torch.optim.AdamW(adp.parameters(), 3e-4, weight_decay=1e-4)
keep = [j for j, t in enumerate(trT) if t is not None]; Ttr = ctext([trT[j] for j in keep]); Itr = trI[keep]; say('train text encoded', len(keep))
byimg = collections.defaultdict(list)
for j, r in enumerate(Itr.tolist()): byimg[r].append(j)
imgs = torch.tensor(sorted(byimg)); best = (-1, None)
def adp_scores(s):
    Sx, rws, _ = sets[s]
    with torch.no_grad(): return 100 * adp.img(F.normalize(Sx['glob'][rws].float(), dim=-1).to(dev)) @ adp.txt(TXT[s]).t()
for e in range(10):
    adp.train()
    for idx in imgs[torch.randperm(len(imgs))].split(1024):
        cj = torch.tensor([random.choice(byimg[int(r)]) for r in idx]); x = adp.img(GL[idx].to(dev)); y = adp.txt(Ttr[cj.to(dev)])
        lo = adp.ls.exp().clamp(max=100) * x @ y.t(); lab = torch.arange(len(idx), device=dev); l = (F.cross_entropy(lo, lab) + F.cross_entropy(lo.t(), lab)) / 2
        opt.zero_grad(); l.backward(); opt.step()
    adp.eval(); v = rec(adp_scores('val'), sets['val'][2][2])['rsum']; say('adapter epoch', e, 'val rsum', v)
    if v > best[0]: best = (v, {k: x.clone() for k, x in adp.state_dict().items()})
adp.load_state_dict(best[1]); adp.eval()
for s in sets: M[s]['adp'] = adp_scores(s)
# ---------------- GG runs (as board.py)
def load(run):
    a = json.loads(open(f'out/gg/runs/{run}/log.txt').readline()[5:].replace("'", '"').replace('True', 'true').replace('False', 'false'))
    m = G.GG(V, a['arm'], d=a['d'], noglobal=a.get('noglobal', False), excl=a.get('excl', False)).to(dev); m.load_state_dict(torch.load(f'out/gg/runs/{run}/best.pt', map_location=dev)); m.eval(); return m
@torch.no_grad()
def cross(m, Sx, rws, C, ib=20, cb=1000):
    nC = len(C[0]); out = torch.zeros(len(rws), nC, device=dev)
    for i in range(0, len(rws), ib):
        s = m.image_state(Sx, rws[i:i + ib], dev); s['T'] = m.tables(s['phi']); ni = len(s['phi'])
        for j in range(0, nC, cb):
            cap = [c[j:j + cb].to(dev) for c in C]; nc = len(cap[0])
            out[i:i + ni, j:j + nc] = m.loglik(s, [c.repeat(ni, *([1] * (c.dim() - 1))) for c in cap], torch.arange(ni, device=dev).repeat_interleave(nc)).reshape(ni, nc)
    return out
for run in sys.argv[1:]:
    m = load(run)
    for s, (Sx, rws, (cs, tx, ci)) in sets.items():
        C = G.encode_all(cs, V); M[s][run] = cross(m, Sx, rws, C) - lme(cross(m, B, torch.arange(1000), C))[None]
    del m; say('scored', run)
# ---------------- combinations, weights from val only
W = (0, .1, .2, .3, .5, .75, 1., 1.5, 2., 3.)
res = {'clip_cal': rec(M['test']['clip'], sets['test'][2][2]), 'calib': kb}
def combo(names):
    best = (-1, None)
    for w in itertools.product(W, repeat=len(names)):
        if names[0] == 'clip' and w[0] == 0: continue
        v = rec(sum(x * M['val'][n] for x, n in zip(w, names)), sets['val'][2][2])['rsum']
        if v > best[0]: best = (v, w)
    t = rec(sum(x * M['test'][n] for x, n in zip(best[1], names)), sets['test'][2][2]); return dict(t, w=best[1], val=best[0])
for n in ['bow', 'adp'] + sys.argv[1:]: res[n + '_alone'] = rec(M['test'][n], sets['test'][2][2]); say(n, 'alone', res[n + '_alone'])
W = (0, .25, .5, .75, 1., 1.5, 2., 3.)
for c in [('clip', 'bow'), ('clip', 'adp')] + [('clip', r) for r in sys.argv[1:]] + [('clip', 'adp', r) for r in sys.argv[1:]] + [('clip', 'adp', 'bow')] + [('clip', 'bow', r) for r in sys.argv[1:]]:
    res['+'.join(c)] = combo(list(c)); say('+'.join(c), res['+'.join(c)])
json.dump(res, open(OUT + 'ctrl.json', 'w'), indent=1); print('DONE')
