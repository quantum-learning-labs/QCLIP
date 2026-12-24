"""Which factor fails on swaps?  2 x 2: pointer {GG, true box} x content {GG, supervised on VG true boxes}, same items for every cell. Eval of GG; the supervised heads are the probe's.
For a 2-noun caption the exact GG score is  p(c) = sum_ab N(a,b) g(a,b), N = pointer mass (nouns + symmetric predicate words), g = role prob or modifier probs, so
  p(c) - p(swap) = sum_ab N(a,b) [2 sigma(D_ab) - 1] = sum_{a<b} [N(a,b) - N(b,a)] tanh(D_ab / 2):  only the ANTISYMMETRIC part of the pointer reaches the decision.
binding contrast  C = sum_{a<b} |N(a,b) - N(b,a)| / sum N   (1 = nouns cleanly bound to different sites, 0 = no swap decision possible whatever the role layer says)."""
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
# ---- supervised heads (as probe.py: potential role form; per-box attribute softmax), one seed each of 3 averaged in logit space
pc = collections.Counter(art(r[2]) for r in P['rel']); PV = {w: k + 1 for k, (w, _) in enumerate(pc.most_common(600))}; ac = collections.Counter(a for r in P['att'] for a in r[1]); AV = {w: k + 1 for k, (w, _) in enumerate(ac.most_common(1500))}
class Pot(nn.Module):
    def __init__(s): super().__init__(); s.h = nn.Sequential(nn.Linear(518, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 128)); s.p = nn.Embedding(len(PV) + 1, 128)
    def eta(s, x, p): return (s.h(x) * s.p(p)[:, None]).sum(-1)                       # x [B, M, 518], p [B]
class Att(nn.Module):
    def __init__(s): super().__init__(); s.f = nn.Sequential(nn.Linear(518, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, len(AV) + 1))
    def forward(s, x): return F.log_softmax(s.f(x), -1)
a, b, p = (torch.tensor([f(r) for r in P['rel']], device=dev) for f in (lambda r: r[0], lambda r: r[1], lambda r: PV.get(art(r[2]), 0)))
bx, y = (torch.tensor(z, device=dev) for z in zip(*[(r[0], AV[w]) for r in P['att'] for w in r[1] if w in AV]))
pots, atts = [], []
for sd in range(3):
    torch.manual_seed(sd); m = Pot().to(dev); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    for e in range(4):
        for i in torch.randperm(len(a), device=dev).split(1024):
            h = m.eta(torch.stack([XG[a[i]], XG[b[i]]], 1), p[i]); l = -F.logsigmoid(h[:, 0] - h[:, 1]).mean(); o.zero_grad(); l.backward(); o.step()
    pots.append(m.eval()); m = Att().to(dev); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    for e in range(4):
        for i in torch.randperm(len(bx), device=dev).split(1024): l = F.nll_loss(m(XG[bx[i]]), y[i]); o.zero_grad(); l.backward(); o.step()
    atts.append(m.eval())
print('supervised heads trained', flush=True)
def iou(A, B):
    ix = (torch.min(A[..., 2], B[..., 2]) - torch.max(A[..., 0], B[..., 0])).clamp(min=0) * (torch.min(A[..., 3], B[..., 3]) - torch.max(A[..., 1], B[..., 1])).clamp(min=0)
    ar = lambda Z: (Z[..., 2] - Z[..., 0]) * (Z[..., 3] - Z[..., 1]); return ix / (ar(A) + ar(B) - ix).clamp(min=1e-6)
@torch.no_grad()
def site_inputs(img, vg):
    """GG sites as probe inputs [B, 2 + NOBJ, 518] (null row = zeros, masked later); geometry normalised by the true image size"""
    wh = torch.tensor([meta[v] for v in vg], dtype=torch.float); bb = Sev['box'][img]; W, H = wh[:, :1], wh[:, 1:]
    x0, y0, x1, y1 = bb.unbind(-1); w, h = ((x1 - x0) / W).clamp(min=1e-3), ((y1 - y0) / H).clamp(min=1e-3); g = torch.stack([(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, w, h, (w * h).log(), torch.ones_like(w)], -1)
    o = torch.cat([F.normalize(Sev['feat'][img].float(), dim=-1), g], -1); gl = torch.cat([F.normalize(Sev['glob'][img].float(), dim=-1), torch.tensor([.5, .5, 1, 1, 0, 1.]).expand(len(img), 6)], -1)
    return torch.cat([torch.zeros(len(img), 1, 518), gl[:, None], o], 1).to(dev)
def boxes_px(idx, vg):
    g = Gm[idx].cpu(); wh = torch.tensor([meta[v] for v in vg], dtype=torch.float); c, s = g[:, :2] * wh, g[:, 2:4] * wh; return torch.cat([c - s / 2, c + s / 2], 1)
import pandas as pd
out = {}; S_ = lambda x: (x > 0).float() + .5 * (x == 0).float()
def prep(test, rows, pos, neg, ids):
    keep = []
    for t in rows:
        q, r = pos[t[0]], neg[t[0]]
        if test == 'aro_rel': good = len(q['nouns']) == 2 and len(q['frames']) == 1 and len(r['frames']) == 1 and r['nouns'] == q['nouns'][::-1] and q['frames'][0] == r['frames'][0] and q['frames'][0][0] == 0 and not any(q['mods'])
        else: good = len(q['nouns']) == 2 and q['nouns'] == r['nouns'] and all(len(x) >= 1 for x in q['mods']) and q['mods'] == r['mods'][::-1] and q['frames'] == r['frames']
        if good and q['nouns'][0] != q['nouns'][1]: keep.append(t)
    return keep
for test, f in (('aro_rel', 'test_rel'), ('aro_att', 'test_att')):
    df = pickle.load(open(D + f'aro/processed/{f}.pkl', 'rb')); rows = prep(test, P['trel'] if test == 'aro_rel' else P['tatt'], st[test]['pos'], st[test]['neg'], None)
    k = [t[0] for t in rows]; vg = [int(df['image_id'].iloc[i]) for i in k]; img = torch.tensor([mp[v] for v in vg]); s_i, o_i = (torch.tensor([t[q] for t in rows], device=dev) for q in (1, 2))
    XS = site_inputs(img, vg); XT = torch.stack([XG[s_i], XG[o_i]], 1); bb = Sev['box'][img]; mk = Sev['mask'][img]; hs, ho = (iou(bb, boxes_px(q.cpu(), vg)[:, None]) * mk for q in (s_i, o_i))
    js, jo = hs.argmax(1), ho.argmax(1); cov = (hs.max(1).values >= .5) & (ho.max(1).values >= .5) & (js != jo); hi = hs.max(1).values >= .9
    cos = (XS[torch.arange(len(k)), js.to(dev) + 2, :512] * XT[:, 0, :512]).sum(-1).cpu(); print(test, 'items', len(k), 'both boxes detected', int(cov.sum()), '| my crop vs REACT crop feature cosine at IoU>.9', round(cos[hi].mean().item(), 3), flush=True)
    mis = prior[test][torch.tensor(k)] < 0; subs = {'all': torch.ones(len(k), dtype=torch.bool), 'mislead': mis}
    if test == 'aro_rel': sp = torch.tensor([art(t[3]) in ('to left of', 'to right of') for t in rows]); subs = {'spatial': sp, 'nonspatial': ~sp, 'nonspatial_mislead': ~sp & mis}
    pos = [st[test]['pos'][i] for i in k]; C = G.encode_all(pos, V); CN = G.encode_all([st[test]['neg'][i] for i in k], V)
    ar = torch.arange(len(k), device=dev); jS, jO = js.to(dev) + 2, jo.to(dev) + 2
    if test == 'aro_rel':
        pi_ = torch.tensor([PV.get(art(t[3]), 0) for t in rows], device=dev)
        with torch.no_grad(): eS = sum(m.eta(XS, pi_) for m in pots) / 3; eT = sum(m.eta(XT, pi_) for m in pots) / 3
        dS = eS[:, :, None] - eS[:, None]; dT_sup = (eT[:, 0] - eT[:, 1]).cpu()
    else:
        a1, a2 = (torch.tensor([AV.get(t[q], 0) for t in rows], device=dev) for q in (3, 4))
        with torch.no_grad(): LS = sum(m(XS) for m in atts) / 3; LT = sum(m(XT) for m in atts) / 3
        g1, g2 = LS[ar, :, a1], LS[ar, :, a2]; dT_sup = (LT[ar, 0, a1] + LT[ar, 1, a2] - LT[ar, 0, a2] - LT[ar, 1, a1]).cpu()
    R = collections.OrderedDict()
    for run in sys.argv[1:] or ['gg_e30_s0', 'gg_e30_s1', 'gg_e30_s2', 'gg_e30_s3', 'gg_e30d64_s0', 'gg_e30d64_s1', 'gg_e30ng_s0', 'gg_e30ng_s1']:
        m = load(run); acc = collections.defaultdict(list); 
        with torch.no_grad():
            for q in torch.arange(len(k)).split(256):
                stt = m.image_state(Sev, img[q], dev); T = m.tables(stt['phi']); n, md, fr, tok, pl = (c[q].to(dev) for c in C); B = len(q); r = torch.arange(B, device=dev); M = stt['phi'].shape[1]
                u = [stt['logpi'] + T['n'][r, :, n[:, z]] for z in (0, 1)]; N = u[0][:, :, None] + u[1][:, None]
                tm = (tok[:, 0] >= 0); N = N + sum(T['t'][r, :, :, tok[:, 0, z].clamp(min=0)] * tm[:, z, None, None] for z in range(G.TT))
                N = N.masked_fill(~(stt['valid'][:, :, None] & stt['valid'][:, None]), -1e4); same = torch.eye(M, dtype=torch.bool, device=dev)[None]
                qd = q.to(dev); lpos, lneg = m.loglik(stt, [c[q].to(dev) for c in C], r), m.loglik(stt, [c[q].to(dev) for c in CN], r)
                if test == 'aro_rel':
                    e = m.eta(stt['phi'], tok)[:, 0]; Dg = e[:, :, None] - e[:, None]; Dp = dS[qd]; tg, ts = torch.tanh(Dg / 2), torch.tanh(Dp / 2)
                else:
                    mt = lambda z, j: (T['m'][r[:, None], :, md[:, z].clamp(min=0)] * (md[:, z] >= 0)[..., None]).sum(1)
                    m1, m2 = mt(0, 0), mt(1, 0); f_ = lambda x1, x2: (x1[:, :, None] + x2[:, None]) ; hi_, lo_ = f_(m1, m2), f_(m2, m1); ref = torch.maximum(hi_, lo_).amax((1, 2), keepdim=True); tg = (hi_ - ref).exp() - (lo_ - ref).exp()
                    h2, l2 = f_(g1[qd], g2[qd]), f_(g2[qd], g1[qd]); ref = torch.maximum(h2, l2)[:, 1:, 1:].amax((1, 2), keepdim=True); ts = (h2 - ref).exp() - (l2 - ref).exp(); ts[:, 0] = 0; ts[:, :, 0] = 0
                w = (N - torch.logsumexp(N.flatten(1), 1)[:, None, None]).exp(); jj = (r, jS[qd], jO[qd])
                acc['full_model'].append(lpos - lneg); acc['ptrGG_GG'].append((w * tg).sum((1, 2))); acc['ptrGG_sup'].append((w * ts).sum((1, 2)))
                acc['ptrTrue_GG'].append(tg[jj]); acc['ptrTrue_sup'].append(ts[jj])
                # hard but still GG's own pointing: exclusion of coincident / near-duplicate sites through the state overlap, det[[1, o], [o, 1]] = 1 - o^2
                acc['contrast'].append((w - w.transpose(1, 2)).abs().sum((1, 2)) / 2); acc['same_site'].append(torch.diagonal(w, dim1=1, dim2=2).sum(1)); acc['right_pair'].append(w[jj]); acc['transposed_pair'].append(w[r, jO[qd], jS[qd]])
                if test == 'aro_rel':   # GG's role layer on the exact true boxes as sites (its own encoder; geometry in its own normalisation is approximated by image size)
                    x = m.enc(XT[qd]) + m.kind[0]; e2 = m.eta(F.normalize(x, dim=-1), tok)[:, 0]; acc['exactbox_GG'].append(e2[:, 0] - e2[:, 1])
        Z = {n_: torch.cat(v).cpu() for n_, v in acc.items()}; r_ = {}
        print('   check: sign agreement of the identity with the exact score', round((torch.sign(Z['full_model']) == torch.sign(Z['ptrGG_GG'])).float().mean().item(), 4))
        for sn, sm in subs.items():
            c = sm & cov; r_[sn] = dict(n=int(sm.sum()), n_cov=int(c.sum()), full_uncovered_too=round(S_(Z['full_model'][sm]).mean().item(), 3), **{n_: round(S_(Z[n_][c]).mean().item(), 3) for n_ in ('ptrGG_GG', 'ptrGG_sup', 'ptrTrue_GG', 'ptrTrue_sup', 'exactbox_GG') if n_ in Z},
                exact_sup=round(S_(dT_sup[c]).mean().item(), 3), **{n_: round(Z[n_][c].mean().item(), 3) for n_ in ('contrast', 'same_site', 'right_pair', 'transposed_pair')})
        R[run] = r_; print(run, json.dumps(r_), flush=True); del m
    out[test] = R
json.dump(out, open('out/gg/probe/fact' + ('_reg' if sys.argv[1:] else '') + '.json', 'w'), indent=1); print('DONE')
