"""Word-guided shortlist over all SAM regions (reports/2026-12-29_shortlist.md): choice on the old items, check on the 734.  shortlist.py <Um dir>"""
import ast, os, sys, types, torch, torch.nn as nn, torch.nn.functional as F
dev, L, K = 'cuda', 28, types.SimpleNamespace(NEG=-1e4); CK = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
def take(f, name): s = open(f'{HERE}/{f}').read(); n = [x for x in ast.parse(s).body if getattr(x, 'name', '') == name]; exec(ast.get_source_segment(s, n[0]), globals())
take('joint.py', 'Joint'); take('mask.py', 'cut'); take('mask.py', 'profile'); IN, SAM = torch.load('shortlist_in.pt'), torch.load('allsam.pt'); PA, WT = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)], torch.tensor([1., 1., -.5, -.5, -.5, -.5], device=dev, dtype=torch.float64)
def iou(a, b): w = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1); A, B = [(q[:, 2:] - q[:, :2]).prod(-1) for q in (a, b)]; return w / (A[:, None] + B[None] - w).clamp(min=1e-9)
def regs(I, pool):
    l = I['box'] if pool == 'labelled' else [torch.cat([d.float(), SAM[i][:38 if pool == '38' else None].float()]) for i, d in zip(I['ids'], I['det'])]; n, m = len(l), max(map(len, l)); b, v = torch.zeros(n, m, 4), torch.zeros(n, m, dtype=torch.bool)
    for i, q in enumerate(l): b[i, :len(q)], v[i, :len(q)] = q, True
    X = []
    for j in torch.arange(n).split(32): q = b[j].to(dev); a, h = profile(q[..., 1] * L, q[..., 3] * L, L), profile(q[..., 0] * L, q[..., 2] * L, L); w = (a[..., None] * h[..., None, :]).flatten(2) + 1e-6; X.append(F.normalize(torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), I['X'][j].to(dev).float()), dim=-1).flatten(2))
    return torch.cat(X), b.to(dev), v.to(dev)
def model(a, s): z = torch.load(f'{CK}/{a}_s{s}.pt', map_location=dev)['model']; M = Joint(IN['nn'], IN['nt'], a).to(dev); M.load_state_dict(z); return M.eval()
@torch.no_grad()
def run(M, I, R, k):
    """right or wrong per item, and the kept regions"""
    out, keep, (X, Bx, V) = [], [], R; n = len(X)
    for j in torch.arange(n, device=dev).split(16):
        x, b, v = X[j], Bx[j], V[j]; nn_, pr = I['noun'][j.cpu()].to(dev), I['pred'][j.cpu()].to(dev); z = torch.cat([x, (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1); h, g = M.h(z), M.g(z)[..., 0]
        if k:
            w = torch.cat([nn_[:, :1, 0], nn_[:, :, 1]], 1); u = (torch.einsum('bmd,bwd->bwm', h, M.E(w)) + g[:, None]).masked_fill(~v[:, None], -1e9); t = u.topk(min(k, u.shape[2]), 2).indices; v = torch.zeros_like(v).scatter_(1, t.flatten(1), True) & v
        S = [torch.logsumexp(M(x, b, v, nn_[:, f], pr[:, f]).double(), 2) for f in range(4)]; base = ((h * M.E(nn_[:, 0, 0])[:, None]).sum(-1) + g).double(); d = torch.stack([torch.logsumexp((S[a] + S[c] - base).masked_fill(~v, -1e9), 1) for a, c in PA], 1) @ WT; out.append((d > 1e-6).double() + .5 * (d.abs() <= 1e-6)); keep.append(v)
    return torch.cat(out).cpu(), torch.cat(keep)
def cover(I, R, v):
    q, o = [], []
    for i, t in enumerate(I['box']): b = R[1][i][v[i]]; c = (iou(t.to(dev), b).max(1).values >= .5).float() if len(b) else torch.zeros(len(t), device=dev); q.append(c[:-4]); o.append(c[-4:])
    return torch.cat(q).mean().item(), torch.cat(o).mean().item(), v.sum(1).float().mean().item()
def ci(x): J = torch.randint(len(x), (10000, len(x)), generator=torch.Generator().manual_seed(0)); q = torch.cat([x[j].mean(1) for j in J.split(1000)]).quantile(torch.tensor([.025, .975]).double()); return x.mean().item(), q[0].item(), q[1].item()
f = lambda m: '%+.3f [%+.3f, %+.3f]' % m; MD = {a: [model(a, s) for s in range(3)] for a in 'CJ'}; KS, OUT = (1, 2, 3, 5, 10, 0), {}
def sweep(I, sets, t):
    T = {}
    for p in dict.fromkeys(p for p, _ in sets):
        R = regs(I, p)
        for k in [k for q, k in sets if q == p]:
            for a in 'CJ': r = [run(M, I, R, k) for M in MD[a]]; T[p, k, a] = torch.stack([x[0] for x in r]).mean(0); c = [cover(I, R, x[1]) for x in r]
            c = [sum(x) / 3 for x in zip(*c)]; print(f"{t} pool {p:8s} k {k or 'all':>3} regions {c[2]:5.1f} covered: instances {c[0]:.3f} objects {c[1]:.3f} | C {T[p, k, 'C'].mean():.3f} J {T[p, k, 'J'].mean():.3f} J - C {f(ci(T[p, k, 'J'] - T[p, k, 'C']))}", flush=True)
    return T
o = sweep(IN['old'], [(p, k) for p in ('38', 'all') for k in KS] + [('labelled', 0)], 'OLD'); print('reference on the old items: automatic J %.3f (group.py .570), labelled J %.3f (group.py .821)' % (o['38', 0, 'J'].mean(), o['labelled', 0, 'J'].mean())); assert abs(o['38', 0, 'J'].mean() - .570) < .004 and abs(o['labelled', 0, 'J'].mean() - .821) < .004
p, k = max(((p, k) for p in ('38', 'all') for k in KS), key=lambda q: o[(*q, 'J')].mean().item()); print('CHOSEN pool', p, 'k', k or 'all'); torch.save(dict(old=o, chosen=(p, k)), 'shortlist_old.pt')
n = sweep(IN['new'], list(dict.fromkeys([('38', 0), (p, k), ('all', 0), ('labelled', 0)])), 'CHECK'); a, b = ci(n[p, k, 'J'] - n['38', 0, 'J']), ci(n[p, k, 'J'] - n[p, k, 'C']); torch.save(dict(old=o, new=n, chosen=(p, k)), 'shortlist_out.pt')
print('MARK 1, J minus reference J, needs +.05 and lower > 0:', f(a), 'PASS' if a[0] >= .05 and a[1] > 0 else 'MISS'); print('MARK 2, J - C, needs +.10 and lower > 0:', f(b), 'PASS' if b[0] >= .10 and b[1] > 0 else 'MISS'); print('SHORTLIST DONE')
