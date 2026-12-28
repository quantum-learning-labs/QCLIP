"""Regrouping test (plan addendum 4): D = L(xy) + L(zw) - 1/2 [L(xz) + L(yw) + L(xw) + L(yz)], L = log p(caption | photo).  Joint sum, separate pointers (0 by algebra), joint sum with a hand-made closeness factor on detected boxes; the same captions on another photo.   -> out/gg/vgx/group.json"""
import json, math, os, re, sys, time, torch, torch.nn.functional as F
sys.argv = ['dials.py', 'none']; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); import clip, dials as X, structure as ST, vgx_ctrlib as Q
Bo, G, dev = X.Bo, X.G, 'cuda'; torch.set_grad_enabled(False); K = G.K; O = 'out/gg/vgx/'; t0 = time.time(); ST.set_lemmas(json.load(open('out/gg/lemmas.json'))); V = Bo.vocab(__import__('pickle').load(open(G.ST, 'rb'))); IT = json.load(open(O + 'group_items.json'))
S = {0: G.load_sites('vgx', 'both'), 1: G.load_sites('eval', 'both')}; row = {0: Bo.imgmap('img_vgx.pt'), 1: Bo.imgmap('img_aro.pt')}; clean = lambda t: re.sub(r'[^\w\s]', ' ', str(t).lower()).strip(); CL = set('shirt pants shorts jacket hat cap shoes shoe jeans coat helmet glasses sunglasses tie dress gloves uniform hair head hand hands arm arms leg legs face eye eyes nose ear ears mouth foot feet tail neck'.split())
def np_(o): w = clean(o).split() or ['a']; return w[-1], w[:-1]
def cap(x, a, b): z = [np_(x['noun'])] + [np_(x['facts'][k]['o']) for k in (a, b)]; return dict(nouns=[q[0] for q in z], mods=[q[1] for q in z], frames=[(0, ' '.join(ST.lem(w, 'p') for w in clean(x['facts'][k]['p']).split()), j + 1) for j, k in enumerate((a, b))])
PAIRS = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]; WT = torch.tensor([1., 1., -.5, -.5, -.5, -.5])
IT = [x for x in IT if all(clean(q['p']) for q in x['facts'])]; caps = [cap(x, a, b) for x in IT for a, b in PAIRS]; C = [c.view(len(IT), 6, *c.shape[1:]) for c in G.encode_all(caps, V)]; voc = {}; ph = torch.full((len(caps), K + 1), -1)
for i, s in enumerate(caps):
    for k in range(3): ph[i, k] = voc.setdefault(' '.join([*s['mods'][k], s['nouns'][k]]), len(voc))
ph = ph.view(len(IT), 6, -1); cl = clip.load('ViT-B/32', device=dev)[0].eval(); Z = torch.cat([F.normalize(cl.encode_text(clip.tokenize(list(voc)[k:k + 512], truncate=True).to(dev)).float(), dim=-1) for k in range(0, len(voc), 512)]).half(); del cl
def close(S, r):
    g = torch.cat([torch.tensor([.5, .5, 1., 1.]).expand(len(r), 1, 4), S['geom'][r][..., :4].float()], 1).to(dev); a, b = g[:, :, None], g[:, None]; d = ((a[..., :2] - b[..., :2]).abs() - (a[..., 2:] + b[..., 2:]) / 2).clamp(min=0).norm(dim=-1) / (a[..., 2] * a[..., 3]).clamp(min=1e-4).sqrt(); return F.pad(-2 * d, (1, 0, 1, 0), value=-1.)
def score(m, H, pool, ix, photo, how):
    o = torch.empty(len(ix), 6)
    for k in range(0, len(ix), 16):
        j = ix[k:k + 16]; r = photo[k:k + 16]; x = m.image_state(S[pool], r, dev); c = [z[j].flatten(0, 1).to(dev) for z in C]; e = None if H is None else H.extra(x['phi'], Z, ph[j].flatten(0, 1).to(dev))[0]; P = Q.grid_ll(G, m, x, c, e, how == 'separate', close(S[pool], r) if how == 'closeness' else None).view(len(j), len(j), 6); o[k:k + 16] = P[torch.arange(len(j)), torch.arange(len(j))].cpu()
    return o
iou = lambda a, b: (lambda w: w[..., 0] * w[..., 1] / (a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - w[..., 0] * w[..., 1]).clamp(min=1e-9))((torch.minimum(a[..., :2] + a[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2) - torch.maximum(a[..., :2] - a[..., 2:] / 2, b[..., :2] - b[..., 2:] / 2)).clamp(min=0))
norm = lambda b, s: [(b[0] + b[2] / 2) / s[0], (b[1] + b[3] / 2) / s[1], b[2] / s[0], b[3] / s[1]]
RUNS = {'C256': [(f'c256_e30d256_s{s}', None) for s in range(3)], 'C256 contrastive': [(f'ctr_ft_s{s}', None) for s in range(3)], 'C256 phrase': [(f'c256_e30d256_s{s}', f'phr_s{s}') for s in range(3)]}; R = {}
for pool in (0, 1):
    ix = torch.tensor([i for i, x in enumerate(IT) if x['pool'] == pool]); X_ = [IT[i] for i in ix]; r = torch.tensor([row[pool][x['i']] for x in X_]); n = len(ix); g = torch.Generator().manual_seed(0)
    b = S[pool]['geom'][r][..., :4].float(); mk = S[pool]['mask'][r]; seen = torch.stack([((iou(b, torch.tensor([norm(x['facts'][k]['box'], x['size']) for x in X_])[:, None]) >= .3) & mk).any(1) for k in range(4)], 1); men = torch.tensor([sum(bool(((iou(b[q], torch.tensor(norm(h, x['size']))[None]) >= .5) & mk[q]).any()) for h in x['men']) for q, x in enumerate(X_)])
    sub = {'all': torch.ones(n, dtype=torch.bool), 'no clothes or body parts': torch.tensor([not any(f['o'] in CL for f in x['facts']) for x in X_]), 'two instances + 3 objects boxed': (men >= 2) & (seen.sum(1) >= 3)}; ids = torch.tensor([x['i'] for x in X_]).unique(return_inverse=True)[1]; print('\n== pool', ('natural-pairs photos', 'ARO photos')[pool], n, 'items', {k: int(v.sum()) for k, v in sub.items()}, flush=True); acc = lambda D: (D > 1e-4).float() + .5 * (D.abs() <= 1e-4).float()
    B = torch.randint(int(ids.max()) + 1, (2000, int(ids.max()) + 1), generator=g); cnt = torch.zeros(2000, int(ids.max()) + 1).scatter_add_(1, B, torch.ones(B.shape))[:, ids]
    def ci(v, k): w = cnt * k; s = ((w * v).sum(1) / w.sum(1).clamp(min=1)).sort().values; return [round(float(z), 3) for z in ((v * k).sum() / k.sum(), s[50], s[1949])]
    for name, runs in RUNS.items():
        for how in ('joint', 'closeness', 'separate'):
            A, W, M_ = [], [], []
            for run, h in runs:
                m = Bo.load(run, V); H = None
                if h: q = torch.load(f'{Bo.R}{h}/best_phr.pt', map_location=dev); m.load_state_dict(q['m']); H = Q.Phrase(m.d).to(dev); H.load_state_dict(q['h']); H.eval()
                D = score(m, H, pool, ix, r, how) @ WT; A.append(acc(D)); M_.append(D.abs().mean())
                if how != 'separate': W.append(torch.stack([acc(score(m, H, pool, ix, r.roll(k), how) @ WT) for k in (1, 7)]).mean(0))
            a = torch.stack(A).mean(0); w = torch.stack(W).mean(0) if W else None; R[f'{pool} {name} {how}'] = {k: dict(right=ci(a, v.float()), wrong=ci(w, v.float()) if W else None, minus=ci(a - w, v.float()) if W else None) for k, v in sub.items()}
            print(f'{name:17s} {how:10s} mean |D| {sum(M_) / 3:.4f} | ' + ' | '.join(f'{k}: {v["right"]} other photo {v["wrong"] and v["wrong"][0]} diff {v["minus"]}' for k, v in R[f'{pool} {name} {how}'].items()), f'[{time.time() - t0:.0f}s]', flush=True)
json.dump(R, open(O + 'group.json', 'w'), indent=1); print('GROUP DONE')
