"""Supply the extent the photo loss cannot identify: a region weight learned from boxes, added to BOTH uses of a region.  obj.py <dir with the model folders>  (theory report, section 11)"""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); s = open(f'{HERE}/crowd.py').read(); a_ = s.index("I = IN['new']"); exec(s[:a_], globals())
def ci(x): J = torch.randint(len(x), (10000, len(x)), generator=torch.Generator().manual_seed(0)); q = torch.cat([x[j].mean(1) for j in J.split(1000)]).quantile(torch.tensor([.025, .975]).double()); return x.mean().item(), q[0].item(), q[1].item()
f3 = lambda m: '%+.3f [%+.3f, %+.3f]' % m; area = lambda b: (b[..., 2:] - b[..., :2]).clamp(min=1e-6).prod(-1)
Z = lambda x, b: torch.cat([x.float(), (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1)
d = torch.load('rel.pt'); assert d['nn'] == IN['nn'] and d['nt'] == IN['nt']; XX, BB, VV = [d[k].to(dev) for k in 'XBV']; Q = {}
for k in ('train', 'held'):
    i, w, t = d[k]['i'].to(dev).repeat_interleave(2), d[k]['noun'].to(dev).flatten(), d[k]['box'].to(dev).view(-1, 4); b = BB[i]
    q = (torch.minimum(b[..., 2:], t[:, None, 2:]) - torch.maximum(b[..., :2], t[:, None, :2])).clamp(min=0).prod(-1); y = (q / (area(b) + area(t)[:, None] - q) >= .5) & VV[i]
    u, inv = (i * d['nn'] + w).unique(return_inverse=True); Y = torch.zeros(len(u), y.shape[1], device=dev).index_add_(0, inv, y.float()) > 0; A = torch.zeros(len(BB), y.shape[1], device=dev).index_add_(0, i, y.float()) > 0; ok = Y.any(1); Q[k] = (u[ok] // d['nn'], u[ok] % d['nn'], Y[ok], i.unique(), A)
assert not set(Q['train'][3].tolist()) & set(Q['held'][3].tolist())
class P(nn.Module):
    def __init__(s, free, k=256): super().__init__(); s.free = free; s.h = nn.Sequential(nn.Linear(260, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 1 if free else k)); s.g = nn.Linear(260, 1); s.E = nn.Embedding(d['nn'], k); nn.init.normal_(s.E.weight, std=.1)
    def forward(s, x, b, w): z = Z(x, b); return s.h(z)[..., 0] if s.free else (s.h(z) * s.E(w)[:, None]).sum(-1) + s.g(z)[..., 0]
def fit(free, sd):
    torch.manual_seed(sd); M = P(free).to(dev); i, w, Y, ph, A = Q['train']; BS, EP = (128, 20) if free else (1024, 12); n_ = len(ph) if free else len(i); st = n_ // BS; opt = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EP * st); best = (1e9,)
    def loss(q, j):
        if free: p = q[3][j]; S = M(XX[p], BB[p], None); return F.binary_cross_entropy_with_logits(S[VV[p]], q[4][p][VV[p]].float())
        S = M(XX[q[0][j]], BB[q[0][j]], q[1][j]).masked_fill(~VV[q[0][j]], -1e4); return (torch.logsumexp(S, 1) - torch.logsumexp(S.masked_fill(~q[2][j], -1e4), 1)).mean()
    for ep in range(EP):
        M.train()
        for j in torch.randperm(n_, device=dev)[:st * BS].split(BS): l = loss(Q['train'], j); opt.zero_grad(); l.backward(); opt.step(); sch.step()
        M.eval()
        with torch.no_grad(): v = torch.stack([loss(Q['held'], j) for j in torch.arange(len(Q['held'][3 if free else 0]), device=dev).split(512)]).mean().item()
        if v < best[0]: best = (v, ep, {k: t.clone() for k, t in M.state_dict().items()})
    M.load_state_dict(best[2]); print(f'region weight {"noun-free" if free else "by noun"} seed {sd}: held loss {best[0]:.3f} epoch {best[1]}', flush=True); return M.eval()
OB = {'O': [fit(True, s) for s in range(3)], 'N': [fit(False, s) for s in range(3)]}
@torch.no_grad()
def acc(M, I, R, cfg, Ob):
    """cfg = list of (arm, lam); arms: '-' none, O noun-free, N by noun, R by noun instead of the model's own noun terms"""
    out = {c: [] for c in cfg}
    for j in torch.arange(len(I['ids']), device=dev).split(16):
        x, b, v = (z[j] for z in R); nn_, pr = I['noun'][j.cpu()].to(dev), I['pred'][j.cpu()].to(dev); assert (nn_[:, :, 0] == nn_[:, :1, 0]).all(); z = Z(x, b); P0 = [M(x, b, v, nn_[:, f], pr[:, f]).double() for f in range(4)]; u0 = ((M.h(z) * M.E(nn_[:, 0, 0])[:, None]).sum(-1) + M.g(z)[..., 0]).double()
        w1 = {'O': Ob['O'](x, b, None).double(), 'N': Ob['N'](x, b, nn_[:, 0, 0]).double()}; w2 = {'O': [w1['O']] * 4, 'N': [Ob['N'](x, b, nn_[:, f, 1]).double() for f in range(4)]}; pv = v[:, :, None] & v[:, None]; PP = None
        if any(a == 'R' for a, _ in cfg):
            PP = []
            for f in range(4): m = (pr[:, f] > 0).float()[..., None]; t = torch.cat([M.Ec(nn_[:, f, 0]), (M.Pc(pr[:, f].clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1), M.Ec(nn_[:, f, 1])], -1); r1, r2 = M.r(t).chunk(2, -1); PP.append((torch.einsum('qmnk,qk->qmn', M.pg(M.pair(b)), r1) + torch.einsum('qmk,qnk->qmn', M.a(z) * r2[:, None], M.b(z))).double())
        for a, lam in cfg:
            if a == '-': S, base = P0, u0
            else: k = 'N' if a == 'R' else a; S = [((PP if a == 'R' else P0)[f] + lam * (w1[k][:, :, None] + w2[k][f][:, None])).masked_fill(~pv, -1e4) for f in range(4)]; base = lam * w1[k] + (0 if a == 'R' else u0)
            L_ = [torch.logsumexp(q, 2) for q in S]; D = torch.stack([torch.logsumexp((L_[p] + L_[q] - base).masked_fill(~v, -1e9), 1) for p, q in PA], 1) @ WT; out[a, lam].append((D > 1e-6).double() + .5 * (D.abs() <= 1e-6))
    return {c: torch.cat(q).cpu() for c, q in out.items()}
CFG = [('-', 0.)] + [(a, l) for a in 'ONR' for l in (.5, 1., 2., 4.)]; OUT = {}
MD = [model('comb_Um', 'J', s) for s in range(3)]; MC = [model('comb_Um', 'C', s) for s in range(3)]
def table(I, pool, cfg, MM=None): R = regs(I, pool); q = [acc(M, I, R, cfg, {k: OB[k][s] for k in OB}) for s, M in enumerate(MM or MD)]; return {c: torch.stack([t[c] for t in q]).mean(0) for c in cfg}
o = table(IN['old'], 'all', CFG); OUT['old'] = o
for c in CFG: print(f'OLD 530 all regions {c}: {o[c].mean():.3f}, against today {f3(ci(o[c] - o[CFG[0]]))}', flush=True)
pick = max(CFG[1:], key=lambda c: o[c].mean().item()); print('CHOSEN', pick, flush=True); cf = [CFG[0], pick]
for pool in ('all', 'labelled'): r = table(IN['new'], pool, cf); OUT['new', pool] = r; g = ci(r[pick] - r[cf[0]]); print(f'CHECK 734 {pool}: today {r[cf[0]].mean():.3f}, with weight {r[pick].mean():.3f}, {f3(g)} | mark', (g[0] >= .05 and g[1] > 0) if pool == 'all' else g[0] >= -.03, flush=True)
OUT['OB'] = {k: [m.state_dict() for m in v] for k, v in OB.items()}; OUT['pick'] = pick; torch.save(OUT, 'obj_out.pt'); print('OBJ DONE')
