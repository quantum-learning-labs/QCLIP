"""Fair word-list baseline: the bag of ctrl.py (whole photo -> words, no boxes, no structure) with the SAME inputs as C64, i.e. B/32 and photo-pass B/16 vectors of the whole photo.
Same captions, same COCO5k protocol as board.py; CLIP calibration, fusion weight and floor picked on 1,000 val photos.  -> out/gg/board/bow2.json"""
import sys, os, json, pickle, collections, math, time, random, itertools, torch
import torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__)); import gg as G
D = G.D; OUT = 'out/gg/board/'; dev = 'cuda'; t0 = time.time()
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
unit = lambda x: F.normalize(x.float(), dim=-1)
G32 = torch.load(D + 'react/graphs_train.pt', map_location='cpu', weights_only=False)['glob'].float(); G16 = G.grid_sites('train', ('glob',))['glob'].float()      # photo as a whole: B/32 (512), B/16 photo pass (128)
X_ = {'b32': unit(G32), 'both': torch.cat([unit(G32), unit(G16)], -1)}; KIND = 'both'; GL = X_[KIND]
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
        super().__init__(); s.f = nn.Sequential(nn.Linear(GL.shape[1], d), nn.GELU(), nn.Dropout(.1), nn.Linear(d, d), nn.GELU())
        s.h = nn.ModuleList([nn.Linear(d, len(V[k])) for k in 'nmt'])
        for k, l in zip('nmt', s.h): nn.init.zeros_(l.weight); l.bias.data = V[k].logp0.clone()
    def tables(s, g): z = s.f(g); return [F.log_softmax(l(z), -1) for l in s.h]          # per image: 3 x [I, V]
    def ll(s, T, C, io):
        return sum((T[h][io[:, None], C[h].clamp(min=0)] * (C[h] >= 0)).sum(1) for h in range(3))
REG = None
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
# ---------------- train and score: 3 seeds with each input; as for GG, a constant floor (default word) may be chosen on val
g16 = {'val': torch.load(OUT + 'bank_grid.pt', weights_only=False)['glob'], 'test': G.grid_sites('eval', ('glob',))['glob']}
feat = lambda k, g32, g: torch.cat([unit(g32), unit(g)], -1).to(dev) if k == 'both' else unit(g32).to(dev)
W = (0, .1, .2, .3, .5, .75, 1., 1.5, 2., 3.); res = dict(clip=rec(M['test']['clip'], sets['test'][2][2]))
low = lambda T, e: T if not e else [torch.logaddexp(t + math.log(1 - e), V[k].logp0.to(dev)[None] + math.log(e)) for k, t in zip('nmt', T)]
for KIND in ('b32', 'both'):
    GL = X_[KIND]
    for seed in range(3):
        torch.manual_seed(seed); random.seed(seed); m = train_bow(); o = {}
        with torch.no_grad():
            for e in (0, .1, .2, .5):
                Tb = low(m.tables(feat(KIND, B['glob'][:1000], g16['val'][:1000])), e); S = {}
                for s_, (Sx, rws, (cs, tx, ci)) in sets.items():
                    C = [c.to(dev) for c in pack(cs)]; Ti = low(m.tables(feat(KIND, Sx['glob'][rws], g16[s_][rws])), e)
                    sc = lambda T: torch.stack([sum((T[h][j][C[h].clamp(min=0)] * (C[h] >= 0)).sum(1) for h in range(3)) for j in range(len(T[0]))])
                    S[s_] = sc(Ti); S[s_] = S[s_] - lme(sc(Tb))[None]
                fv = {w: rec(M['val']['clip'] + w * S['val'], sets['val'][2][2])['rsum'] for w in W}; w = max(fv, key=fv.get); c = sets['test'][2][2]
                o[e] = dict(alone=rec(S['test'], c)['rsum'], fused=rec(M['test']['clip'] + w * S['test'], c)['rsum'], w=w, val_alone=rec(S['val'], sets['val'][2][2])['rsum'], val_fused=fv[w])
        res[f'{KIND}_s{seed}'] = o; say(KIND, seed, json.dumps(o))
        json.dump(res, open(OUT + 'bow2.json', 'w'), indent=1)
for k in ('b32', 'both'):
    q = [res[f'{k}_s{s_}'] for s_ in range(3)]
    for x in ('alone', 'fused'):
        e = max(q[0], key=lambda e: sum(z[e]['val_' + x] for z in q)); mean = lambda e: sum(z[e][x] for z in q) / 3
        print(f'word list on {k}: {x} plain {mean(0):.1f} | floor chosen on val ({e}) {mean(e):.1f}   seeds', [z[0][x] for z in q])
print('BOW2 DONE')
