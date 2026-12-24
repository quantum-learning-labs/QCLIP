"""Direction from the image alone.  Noun pairs attested in both directions, equally many of each, so any word-only rule is at .5 by construction.  True boxes; 50% of images held out for the supervised head (GG saw captions of these images, never the relations).  Supervised = potential head on VG boxes."""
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
    m = G.GG(V, a['arm'], d=a['d'], noglobal=a.get('noglobal', False), excl=a.get('excl', False), geo=a.get('geo', False), grid=a.get('grid', ''), names=a.get('names', 'pos')).to(dev); m.load_state_dict(torch.load(f'out/gg/runs/{run}/best.pt', map_location=dev)); return m.eval()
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
class Pot(nn.Module):
    def __init__(s, k): super().__init__(); s.k = k; s.h = nn.Sequential(nn.Linear(518, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 128)); s.p = nn.Embedding(len(PV) + 1, 128)
    def eta(s, x, p):
        if s.k == 'crop': x = torch.cat([x[..., :512], x[..., 512:] * 0], -1)
        if s.k == 'geom': x = torch.cat([x[..., :512] * 0, x[..., 512:]], -1)
        return (s.h(x) * s.p(p)[:, None]).sum(-1)
T_ = lambda q, f: torch.tensor([f(r) for r in q], device=dev); a, b, p = T_(tr, lambda r: r[0]), T_(tr, lambda r: r[1]), T_(tr, lambda r: PV.get(r[2], 0)); A, B, Pp = T_(te, lambda r: r[0]), T_(te, lambda r: r[1]), T_(te, lambda r: PV[r[2]])
XT = torch.stack([XG[A], XG[B]], 1); cl = torch.tensor([r[5] for r in te]); res = {}; W_ = {'img': cl[known].tolist()}
def rep(n, d):
    w = ((d > 0).float() + .5 * (d == 0).float()).cpu(); r = {}
    for sn, m in (('all', known), ('geometric', known & sp), ('other', known & ~sp)):
        u, inv = torch.unique(cl[m], return_inverse=True); s = torch.zeros(len(u)).index_add_(0, inv, w[m]); c = torch.zeros(len(u)).index_add_(0, inv, torch.ones(int(m.sum())))
        q = torch.randint(len(u), (1000, len(u)), generator=torch.Generator().manual_seed(0)); bt = (s[q].sum(1) / c[q].sum(1)).sort().values; r[sn] = [round(w[m].mean().item(), 3), round(bt[25].item(), 3), round(bt[975].item(), 3), int(m.sum())]
    res[n] = r; W_[n] = w[known].tolist(); print(n, r, flush=True)
for k in ('full', 'crop', 'geom'):
    torch.manual_seed(0); m = Pot(k).to(dev); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    for e in range(4):
        for i in torch.randperm(len(a), device=dev).split(1024): h = m.eta(torch.stack([XG[a[i]], XG[b[i]]], 1), p[i]); l = -F.logsigmoid(h[:, 0] - h[:, 1]).mean(); o.zero_grad(); l.backward(); o.step()
    m.eval()
    with torch.no_grad(): h = m.eta(XT, Pp); rep('supervised_' + k, h[:, 0] - h[:, 1])
for run in sys.argv[1:] or ['gg_e30_s0', 'gg_e30_s1', 'gg_e30_s2', 'gg_e30_s3', 'gg_e30d64_s0', 'gg_e30d64_s1', 'gg_e30ng_s0', 'gg_e30ng_s1', 'ggp_e30_s0', 'ggp_e30_s1', 'ggp_e30d64_s0', 'ggp_e30d64_s1', 'ggp_e30ng_s0', 'ggp_e30ng_s1']:
    m = load(run)
    with torch.no_grad(): e = m.eta(m.role_state(XT), tk[:, None])[:, 0]; rep(run, e[:, 0] - e[:, 1])
BP = os.environ.get('BAL_OUT', 'balanced'); SF = '_' + sys.argv[1] if sys.argv[1:] else ''; json.dump(res, open(f'out/gg/probe/{BP}{SF}.json', 'w'), indent=1); json.dump(W_, open(f'out/gg/probe/{BP}_items{SF}.json', 'w')); print('DONE')
