"""Can a region's description tell whole from piece when the right region is known?  (reports/2026-12-30_crowding_theory.md, section 6)  Cluster, in comb/f2: rel.pt, dis_photos.zip"""
import ast, io, os, sys, time, zipfile, numpy as np, torch, torch.nn as nn, torch.nn.functional as F; from PIL import Image; from concurrent.futures import ThreadPoolExecutor
dev, L = 'cuda', 28; W = dict(dev=dev, torch=torch, F=F, sys=sys, np=np, Image=Image); exec('@torch.no_grad()\ndef feats' + open('group.py').read().split('@torch.no_grad()\ndef feats')[1].split('def prep')[0], W); s = open('mask.py').read(); [exec(ast.get_source_segment(s, x), globals()) for x in ast.parse(s).body if getattr(x, 'name', '') in ('cut', 'profile')]
d = torch.load('rel.pt'); imtr = torch.load('../../gg/data/react/img_coco_train2017.pt', weights_only=False); coco = {int(r): int(c) for c, r in imtr.items()}; row = {}
for k in ('train', 'held'): row.update(zip(d[k]['i'].tolist(), d[k]['row'].tolist()))
use = sorted(row); z = zipfile.ZipFile('dis_photos.zip'); have = set(z.namelist()); use = [i for i in use if f'{coco[row[i]]}.jpg' in have]; at = {i: j for j, i in enumerate(use)}; ix = torch.tensor(use); B, V = d['B'][ix], d['V'][ix]; X = d['X'][ix]; n, m = B.shape[:2]; print('photos', n, 'regions', m, flush=True)
def wt(b): a, h = profile(b[..., 1] * L, b[..., 3] * L, L), profile(b[..., 0] * L, b[..., 2] * L, L); return (a[..., None] * h[..., None, :]).flatten(2)
def pool(w, R): w = w + 1e-6; return F.normalize(torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), R), dim=-1).flatten(2)
class Pre:
    def __init__(s, p): s.d = {q: np.asarray(p.resize((q, q), Image.BICUBIC)) for q in (448, 392)}
    def resize(s, q, _): return s.d[q[0]]
if not os.path.exists('probe_feat.pt'):
    RG, GR = torch.zeros(n, m, 256, dtype=torch.float16), torch.zeros(n, m, 9, 256, dtype=torch.float16); t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for k in range(0, n, 512):
            im = list(ex.map(lambda i: Pre(Image.open(io.BytesIO(z.read(f'{coco[row[i]]}.jpg'))).convert('RGB')), use[k:k + 512])); R = W['feats'](im)
            for j in torch.arange(len(im)).split(32):
                b, r = B[k + j].to(dev), R[j].to(dev).float(); w = wt(b); q = (b[..., 2:] - b[..., :2]) / 4; big = torch.cat([b[..., :2] - q, b[..., 2:] + q], -1).clamp(0, 1); RG[k + j] = pool((wt(big) - w).clamp(min=0), r).half().cpu()
                e = (b[..., 2:] - b[..., :2]) / 3
                for c in range(9): lo = b[..., :2] + e * torch.tensor([c % 3, c // 3], device=dev); GR[k + j, :, c] = pool(wt(torch.cat([lo, lo + e], -1)), r).half().cpu()
                if k == 0 and int(j[0]) == 0: v = V[j]; a, o = pool(w, r).cpu()[v], X[j].float()[v]; print('mean states against rel.pt, relative difference %.4f' % ((a - o).norm() / o.norm()).item(), flush=True); assert (a - o).norm() / o.norm() < .02
    torch.save((RG, GR), 'probe_feat.pt'); print(f'features {time.time() - t0:.0f}s', flush=True)
RG, GR = torch.load('probe_feat.pt'); area = lambda b: (b[..., 2:] - b[..., :2]).clamp(min=1e-6).prod(-1)
def inter(a, b): return (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
Q = {}
for k in ('train', 'held'):
    T = {}
    for i, nn_, bx in zip(d[k]['i'].tolist(), d[k]['noun'].tolist(), d[k]['box'].tolist()):
        if i in at: [T.setdefault((at[i], w), []).append(b) for w, b in zip(nn_, bx)]
    y, pc, su = [torch.zeros(len(T), m, dtype=torch.bool) for _ in range(3)]
    for j, ((i, w), bs) in enumerate(T.items()): t = torch.tensor(bs); q = inter(B[i], t); io_ = q / (area(B[i])[:, None] + area(t)[None] - q); y[j] = (io_ >= .5).any(1) & V[i]; pc[j] = ~y[j] & (q / area(B[i])[:, None] >= .7).any(1) & V[i]; su[j] = ~y[j] & ~pc[j] & (q / area(t)[None] >= .7).any(1) & V[i]
    ok = y.any(1); Q[k] = [t[ok].to(dev) for t in (torch.tensor([i for i, _ in T]), torch.tensor([w for _, w in T]), y, pc, su)]; print(k, 'noun queries', len(T), 'with a right region', int(ok.sum()), flush=True)
hp = Q['held'][0].unique(); sel = torch.isin(Q['held'][0], hp[::2]); D_ = {k: v.to(dev) for k, v in dict(X=X, RG=RG, GR=GR, B=B, V=V).items()}
class P(nn.Module):
    def __init__(s, arm, k=256): super().__init__(); s.arm = arm; s.c = nn.Linear(256, 64); i = 260 + (256 if arm in ('ring', 'both') else 0) + (576 if arm in ('grid', 'both') else 0); s.h = nn.Sequential(nn.Linear(i, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, k)); s.g = nn.Linear(i, 1); s.E = nn.Embedding(d['nn'], k); nn.init.normal_(s.E.weight, std=.1)
    def forward(s, i, w):
        b = D_['B'][i]; z = [D_['X'][i].float(), (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]]
        if s.arm in ('ring', 'both'): z.append(D_['RG'][i].float())
        if s.arm in ('grid', 'both'): z.append(s.c(D_['GR'][i].float()).flatten(2))
        z = torch.cat(z, -1); return ((s.h(z) * s.E(w)[:, None]).sum(-1) + s.g(z)[..., 0]).masked_fill(~D_['V'][i], -1e4)
R = {}
for arm in ('base', 'ring', 'grid', 'both'):
    out = []
    for sd in range(3):
        torch.manual_seed(sd); M = P(arm).to(dev); i, w, y, _, _ = Q['train']; EP, BS = 12, 1024; st = len(i) // BS; opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EP * st); best = (-1,)
        for ep in range(EP):
            M.train()
            for j in torch.randperm(len(i), device=dev)[:st * BS].split(BS): S = M(i[j], w[j]); l = (torch.logsumexp(S, 1) - torch.logsumexp(S.masked_fill(~y[j], -1e4), 1)).mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step()
            M.eval(); hi, hw, hy, hp_, hs = Q['held']
            with torch.no_grad(): S = torch.cat([M(a, b) for a, b in zip(hi.split(2048), hw.split(2048))]); t = S.argmax(1)[:, None]; r = torch.stack([hy.gather(1, t)[:, 0], hp_.gather(1, t)[:, 0], hs.gather(1, t)[:, 0], (S.softmax(1) * hy).sum(1)], 1).float()
            a = r[sel, 0].mean().item()
            if a > best[0]: best = (a, ep, r[~sel].cpu())
        out.append(best[2]); print(f'{arm}:{sd} chosen on half {best[0]:.3f} epoch {best[1]} | other half: right {best[2][:, 0].mean():.3f}', flush=True)
    R[arm] = torch.stack(out).mean(0)
ph = Q['held'][0][~sel].cpu().unique(return_inverse=True)[1]; u = int(ph.max()) + 1; J = torch.randint(u, (10000, u), generator=torch.Generator().manual_seed(0)); cnt = torch.bincount(ph).float()
def ci(x): s = torch.zeros(u).index_add_(0, ph, x); q = (s[J].sum(1) / cnt[J].sum(1)).quantile(torch.tensor([.025, .975])); return f'{x.mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]', x.mean().item(), q[0].item()
for a, r in R.items(): m_ = r.mean(0); print(f'PROBE {a}: right {m_[0]:.3f} piece {m_[1]:.3f} surrounding {m_[2]:.3f} elsewhere {1 - m_[:3].sum():.3f} | mass on right {m_[3]:.3f} | right minus base {ci(r[:, 0] - R["base"][:, 0])[0]} | piece minus base {ci(r[:, 1] - R["base"][:, 1])[0]}')
b = max(('ring', 'grid', 'both'), key=lambda a: R[a][:, 0].mean().item()); c = ci(R[b][:, 0] - R['base'][:, 0]); print('MARK', b, 'minus base, needs +.05 and lower > 0:', c[0], 'PASS' if c[1] >= .05 and c[2] > 0 else 'MISS'); torch.save(R, 'probe_out.pt'); print('PROBE DONE')
