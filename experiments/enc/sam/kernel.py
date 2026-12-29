"""Two facts share an object, not a region: kernel in place of the copy tensor (reports/2026-12-29_distractors.md, second part).  kernel.py <Um dir>"""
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
def kern(b, v, k):
    w = (torch.minimum(b[:, :, None, 2:], b[:, None, :, 2:]) - torch.maximum(b[:, :, None, :2], b[:, None, :, :2])).clamp(min=0).prod(-1); a = (b[..., 2:] - b[..., :2]).clamp(min=0).prod(-1); A, B = a[:, :, None], a[:, None]; q = w / (torch.minimum(A, B) if k[0] == 'part' else A + B - w).clamp(min=1e-9); q = ((q >= k[1]) | torch.eye(b.shape[1], dtype=torch.bool, device=dev)) & v[:, :, None] & v[:, None]; g = q.sum(2).clamp(min=1).double().log(); return torch.where(q, -(g[:, :, None] + g[:, None]) / 2, torch.tensor(-1e9, device=dev, dtype=torch.float64))
@torch.no_grad()
def run(M, I, R, k):
    """right or wrong per item, and the kept regions"""
    out, keep, (X, Bx, V) = [], [], R; n = len(X)
    for j in torch.arange(n, device=dev).split(16):
        x, b, v = X[j], Bx[j], V[j]; nn_, pr = I['noun'][j.cpu()].to(dev), I['pred'][j.cpu()].to(dev); z = torch.cat([x, (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1); h, g = M.h(z), M.g(z)[..., 0]
        KM = None if k is None else kern(b, v, k)
        S = [torch.logsumexp(M(x, b, v, nn_[:, f], pr[:, f]).double(), 2) for f in range(4)]; base = ((h * M.E(nn_[:, 0, 0])[:, None]).sum(-1) + g).double(); d = torch.stack([torch.logsumexp((S[a] + S[c] - base).masked_fill(~v, -1e9), 1) if k is None else torch.logsumexp(((S[a] - base / 2)[:, :, None] + (S[c] - base / 2)[:, None] + KM).flatten(1), 1) for a, c in PA], 1) @ WT; out.append((d > 1e-6).double() + .5 * (d.abs() <= 1e-6)); keep.append(v)
    return torch.cat(out).cpu(), torch.cat(keep)
def cover(I, R, v):
    q, o = [], []
    for i, t in enumerate(I['box']): b = R[1][i][v[i]]; c = (iou(t.to(dev), b).max(1).values >= .5).float() if len(b) else torch.zeros(len(t), device=dev); q.append(c[:-4]); o.append(c[-4:])
    return torch.cat(q).mean().item(), torch.cat(o).mean().item(), v.sum(1).float().mean().item()
def ci(x): J = torch.randint(len(x), (10000, len(x)), generator=torch.Generator().manual_seed(0)); q = torch.cat([x[j].mean(1) for j in J.split(1000)]).quantile(torch.tensor([.025, .975]).double()); return x.mean().item(), q[0].item(), q[1].item()
f = lambda m: '%+.3f [%+.3f, %+.3f]' % m; MD = {a: [model(a, s) for s in range(3)] for a in 'CJ'}; KS = [None, ('part', .7), ('part', .9), ('iou', .5), ('iou', .7)]
def sweep(I, ks, t):
    T = {}
    for p in ('all', '38', 'labelled'):
        R = regs(I, p)
        for k in ks:
            for a in 'CJ': T[p, k, a] = torch.stack([run(M, I, R, k)[0] for M in MD[a]]).mean(0)
            print(f"{t} pool {p:8s} kernel {str(k):14s} C {T[p, k, 'C'].mean():.3f} J {T[p, k, 'J'].mean():.3f} J - C {f(ci(T[p, k, 'J'] - T[p, k, 'C']))} | J minus today {f(ci(T[p, k, 'J'] - T[p, None, 'J']))}", flush=True)
    return T
I = {k: (v[:32] if torch.is_tensor(v) else v[:32]) for k, v in IN['old'].items()}; R = regs(I, 'all'); a, b = run(MD['J'][0], I, R, None)[0], run(MD['J'][0], I, R, ('iou', 1.01))[0]; print('identity kernel equals the copy tensor on', int((a == b).sum()), 'of 32'); assert (a == b).all()
o = sweep(IN['old'], KS, 'OLD'); assert abs(o['all', None, 'J'].mean() - .608) < .003; c = max(KS[1:], key=lambda k: o['all', k, 'J'].mean().item()); print('CHOSEN', c); n = sweep(IN['new'], KS, '734'); torch.save(dict(old=o, new=n, chosen=c), 'kernel_out.pt')
a, b = ci(n['all', c, 'J'] - n['all', None, 'J']), ci(n['labelled', c, 'J'] - n['labelled', None, 'J']); print('MARK 1, all regions, J minus today, needs +.05 and lower > 0:', f(a), 'PASS' if a[0] >= .05 and a[1] > 0 else 'MISS'); print('MARK 2, labelled, needs >= -.03:', f(b), 'PASS' if b[0] >= -.03 else 'MISS'); print('KERNEL DONE')
