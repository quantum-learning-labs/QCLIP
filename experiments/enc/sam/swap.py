"""Which half of the model misreads pieces?  One half at a time reads the labelled parent object instead of the added region.  swap.py <dir with the model folders>  (theory report, section 9)"""
import os
HERE = os.path.dirname(os.path.abspath(__file__)); s = open(f'{HERE}/crowd.py').read(); exec(s[:s.index("for c in ('comb_Um'")], globals())
X, B, V = add('overlap', 100); m0 = XL.shape[1]; N = X.shape[1]; PR = torch.arange(N, device=dev).expand(n, -1).clone()
for i in range(n): w = inter(B[i], BL[i]); p = torch.maximum(w / area(B[i])[:, None], w / area(BL[i])[None]).masked_fill(~VL[i][None], -1); a = p.argmax(1); PR[i, m0:] = a[m0:]
assert V.gather(1, PR)[V].all()
g = lambda t: t.gather(1, PR.view(n, N, *[1] * (t.dim() - 2)).expand(-1, -1, *t.shape[2:])); XP, BP = g(X), g(B)
Z = lambda x, b: torch.cat([x, (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1)
def noun(M, x, b, v, t, nn_): z = Z(x, b); h, gg = M.h(z), M.g(z)[..., 0]; e1, e2 = M.q(t).chunk(2, -1); f = [((h * q[:, None]).sum(-1) + gg).masked_fill(~v, K.NEG) for q in (M.E(nn_[:, 0]) + e1, M.E(nn_[:, 1]) + e2)]; return f[0][:, :, None] + f[1][:, None]
def text(M, nn_, p): m = (p > 0).float()[..., None]; return torch.cat([M.Ec(nn_[:, 0]), (M.Pc(p.clamp(min=0)) * m).sum(1) / m.sum(1).clamp(min=1), M.Ec(nn_[:, 1])], -1)
ARMS = {'all own': (0, 0, 0), 'pair geometry on parent': (0, 1, 0), 'pair appearance on parent': (0, 0, 1), 'pair on parent': (0, 1, 1), 'noun on parent': (1, 0, 0), 'all on parent': (1, 1, 1)}
@torch.no_grad()
def swap(M):
    out = {a: [] for a in ARMS}
    for j in torch.arange(n, device=dev).split(16):
        o, r, v = (X[j], B[j]), (XP[j], BP[j]), V[j]; nn_, pr = I['noun'][j.cpu()].to(dev), I['pred'][j.cpu()].to(dev); T = [[], [], []]
        for f in range(4):
            t = text(M, nn_[:, f], pr[:, f]); r1, r2 = M.r(t).chunk(2, -1)
            T[0].append([noun(M, *q, v, t, nn_[:, f]) for q in (o, r)]); T[1].append([torch.einsum('qmnk,qk->qmn', M.pg(M.pair(q[1])), r1) for q in (o, r)]); T[2].append([torch.einsum('qmk,qnk->qmn', M.a(Z(*q)) * r2[:, None], M.b(Z(*q))) for q in (o, r)])
            if j[0] == 0: assert (sum(T[k][f][0] for k in range(3)) - M(*o, v, nn_[:, f], pr[:, f]))[v[:, :, None] & v[:, None]].abs().max() < 1e-2
        for a, c in ARMS.items():
            S = [torch.logsumexp(sum(T[k][f][c[k]] for k in range(3)).double(), 2) for f in range(4)]; z = Z(*(r if c[0] else o)); base = ((M.h(z) * M.E(nn_[:, 0, 0])[:, None]).sum(-1) + M.g(z)[..., 0]).double(); d = torch.stack([torch.logsumexp((S[p] + S[q] - base).masked_fill(~v, -1e9), 1) for p, q in PA], 1) @ WT; out[a].append((d > 1e-6).double() + .5 * (d.abs() <= 1e-6))
    return {a: torch.cat(q).cpu() for a, q in out.items()}
O3 = {}
for c in ('comb_Um', 'comb_Us', 'joint'):
    MD = [model(c, 'J', s) for s in range(3)]; lab = torch.stack([run(M, (XL, BL, VL))[0] for M in MD]).mean(0); q = [swap(M) for M in MD]; R = {a: torch.stack([x[a] for x in q]).mean(0) for a in ARMS}; own = R['all own']; print(f'{c}: labelled {lab.mean():.3f}', flush=True)
    for a, r in R.items(): print(f'  SWAP {c} {a:26s} {r.mean():.3f}, against all own {f3(ci(r - own))}, share of the loss recovered {((r - own).mean() / (lab - own).mean()).item():.2f}', flush=True)
    O3[c] = dict(lab=lab, **R)
torch.save(O3, 'swap_out.pt'); print('SWAP DONE')
