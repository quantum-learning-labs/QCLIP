"""Between- and within-object parts of the two-fact score (oracle partition), and one box per object by suppression (no oracle).  cov.py <dir with the model folders>  (theory report, section 13)"""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); s = open(f'{HERE}/crowd.py').read(); exec(s[:s.index("for c in ('comb_Um'")], globals()); OUT = {}
Z = lambda x, b: torch.cat([x.float(), (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1)
def dec(L_, base): D = torch.stack([torch.logsumexp((L_[p] + L_[q] - base).masked_fill(base < -5e3, -1e9), 1) for p, q in PA], 1) @ WT; return (D > 1e-6).double() + .5 * (D.abs() <= 1e-6)
sub = lambda M, z, w: ((M.h(z) * M.E(w)[:, None]).sum(-1) + M.g(z)[..., 0]).double()
# ---- A. oracle partition, labelled + 100 overlapping regions
X, B, V = add('overlap', 100); m0 = XL.shape[1]; N = X.shape[1]; PR = torch.arange(N, device=dev).expand(n, -1).clone()
for i in range(n): w = inter(B[i], BL[i]); p = torch.maximum(w / area(B[i])[:, None], w / area(BL[i])[None]).masked_fill(~VL[i][None], -1); PR[i, m0:] = p.argmax(1)[m0:]
g = lambda t: t.gather(1, PR.view(n, N, *[1] * (t.dim() - 2)).expand(-1, -1, *t.shape[2:])); XP, BP = g(X), g(B)
@torch.no_grad()
def parts(M):
    o = {k: [] for k in ('own', 'subject reads parent', 'object reads parent', 'both read parent', 'evidence pooled per object')}
    for j in torch.arange(n, device=dev).split(16):
        v = V[j]; x2, b2, v2 = torch.cat([X[j], XP[j]], 1), torch.cat([B[j], BP[j]], 1), torch.cat([v, v], 1); nn_, pr = I['noun'][j.cpu()].to(dev), I['pred'][j.cpu()].to(dev); S = [M(x2, b2, v2, nn_[:, f], pr[:, f]).double() for f in range(4)]; u = sub(M, Z(x2, b2), nn_[:, 0, 0]).masked_fill(~v2, -1e4)
        for k, (a, c) in {'own': (0, 0), 'subject reads parent': (1, 0), 'object reads parent': (0, 1), 'both read parent': (1, 1)}.items(): o[k].append(dec([torch.logsumexp(q[:, a * N:(a + 1) * N, c * N:(c + 1) * N], 2) for q in S], u[:, a * N:(a + 1) * N]))
        G = F.one_hot(PR[j], N).bool().transpose(1, 2) & v[:, None]; grp = lambda t: torch.logsumexp(t[:, None].masked_fill(~G, -1e4), 2); o['evidence pooled per object'].append(dec([grp(torch.logsumexp(q[:, :N, :N], 2)) for q in S], grp(u[:, :N])))
    return {k: torch.cat(q).cpu() for k, q in o.items()}
for c in ('comb_Um', 'comb_Us', 'joint'):
    MD = [model(c, 'J', s) for s in range(3)]; lab = torch.stack([run(M, (XL, BL, VL))[0] for M in MD]).mean(0); q = [parts(M) for M in MD]; R = {k: torch.stack([t[k] for t in q]).mean(0) for k in q[0]}; own = R['own']; OUT['parts', c] = R; print(f'{c}: labelled {lab.mean():.3f}')
    for k, r in R.items(): print(f'  PARTS {c} {k:27s} {r.mean():.3f}, {f3(ci(r - own))}, share recovered {((r - own).mean() / (lab - own).mean()).item():.2f}', flush=True)
# ---- B. one region per object and noun: suppression, all automatic regions
sd = torch.load('obj_out.pt')['OB']
class P(nn.Module):
    def __init__(s, free, k=256): super().__init__(); s.free = free; s.h = nn.Sequential(nn.Linear(260, 512), nn.GELU(), nn.Dropout(.1), nn.Linear(512, 1 if free else k)); s.g = nn.Linear(260, 1); s.E = nn.Embedding(IN['nn'], k)
    def forward(s, x, b, w): z = Z(x, b); return s.h(z)[..., 0] if s.free else (s.h(z) * s.E(w)[:, None]).sum(-1) + s.g(z)[..., 0]
def ld(k, i): m = P(k == 'O').to(dev); m.load_state_dict(sd[k][i]); return m.eval()
OB = {k: [ld(k, i) for i in range(3)] for k in 'ON'}; KS = (3, 5, 10, 40); CF = [('-', 0, 0)] + [(a, t, k) for a in ('U', 'N', 'O') for t in (.5, .7) for k in KS]
def nms(sc, v, IM, t):                      # rank at which each region is kept (1-based), 0 = suppressed; IM = intersection over the smaller region
    live, rank = v.clone(), torch.zeros_like(sc, dtype=torch.long); q = torch.arange(len(sc), device=dev)
    for r in range(1, max(KS) + 1): a = sc.masked_fill(~live, -1e9).argmax(1); ok = live[q, a]; rank[q[ok], a[ok]] = r; live = live & ~(IM[q, a] >= t); live[q, a] = False
    return rank
@torch.no_grad()
def keep(M, I_, R, ob, cfg):
    o = {c: [] for c in cfg}
    for j in torch.arange(len(I_['ids']), device=dev).split(16):
        x, b, v = (z[j] for z in R); nn_, pr = I_['noun'][j.cpu()].to(dev), I_['pred'][j.cpu()].to(dev); z = Z(x, b); S = [M(x, b, v, nn_[:, f], pr[:, f]).double() for f in range(4)]; u = sub(M, z, nn_[:, 0, 0]).masked_fill(~v, -1e4); W5 = [nn_[:, 0, 0]] + [nn_[:, f, 1] for f in range(4)]
        w = (torch.minimum(b[:, :, None, 2:], b[:, None, :, 2:]) - torch.maximum(b[:, :, None, :2], b[:, None, :, :2])).clamp(min=0).prod(-1); ar = (b[..., 2:] - b[..., :2]).clamp(min=1e-6).prod(-1); IM = (w / torch.minimum(ar[:, :, None], ar[:, None])).repeat(5, 1, 1); RK = {}
        for a in {c[0] for c in cfg} - {'-'}: sc = torch.cat([sub(M, z, q).float() if a == 'U' else ob[a](x, b, q) for q in W5]); [RK.__setitem__((a, t), nms(sc, v.repeat(5, 1), IM, t).view(5, len(j), -1)) for t in {c[1] for c in cfg if c[0] == a}]
        for a, t, k in cfg:
            if a == '-': o[a, t, k].append(dec([torch.logsumexp(q, 2) for q in S], u)); continue
            K_ = (RK[a, t] > 0) & (RK[a, t] <= k); o[a, t, k].append(dec([torch.logsumexp(S[f].masked_fill(~(K_[0][:, :, None] & K_[1 + f][:, None]), -1e4), 2) for f in range(4)], u.masked_fill(~K_[0], -1e4)))
    return {c: torch.cat(q).cpu() for c, q in o.items()}
MD = [model('comb_Um', 'J', s) for s in range(3)]
def table(I_, pool, cfg): R = regs(I_, pool); q = [keep(M, I_, R, {k: OB[k][s] for k in OB}, cfg) for s, M in enumerate(MD)]; return {c: torch.stack([t[c] for t in q]).mean(0) for c in cfg}
o = table(IN['old'], 'all', CF); OUT['old'] = o
for c in CF: print(f'OLD 530 all {c}: {o[c].mean():.3f}, {f3(ci(o[c] - o[CF[0]]))}', flush=True)
pick = max(CF[1:], key=lambda c: o[c].mean().item()); print('CHOSEN', pick, flush=True); OUT['pick'] = pick
for pool, R in (('all', (XA, BA, VA)), ('labelled', (XL, BL, VL))): r = table(I, pool, [CF[0], pick]); OUT['new', pool] = r; e = ci(r[pick] - r[CF[0]]); print(f'CHECK 734 {pool}: today {r[CF[0]].mean():.3f}, one region per object {r[pick].mean():.3f}, {f3(e)} | mark', (e[0] >= .05 and e[1] > 0) if pool == 'all' else e[0] >= -.03, flush=True)
torch.save(OUT, 'cov_out.pt'); print('COV DONE')
