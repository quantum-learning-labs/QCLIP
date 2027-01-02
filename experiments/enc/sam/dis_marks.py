"""Choice (old items) and marks (953 photos) of the models trained with SAM distractors (reports/2026-12-29_distractors.md).  dis_marks.py <out dir with comb_Um, comb_Us, comb_Ux>"""
import ast, os, sys, types, torch, torch.nn as nn, torch.nn.functional as F
dev, L, K = 'cuda', 28, types.SimpleNamespace(NEG=-1e4); CK = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
def take(f, name): s = open(f'{HERE}/{f}').read(); n = [x for x in ast.parse(s).body if getattr(x, 'name', '') == name]; exec(ast.get_source_segment(s, n[0]), globals())
take('joint.py', 'Joint'); take('mask.py', 'cut'); take('mask.py', 'profile'); IN, SAM = torch.load('shortlist_in.pt'), {**torch.load('allsam.pt'), **torch.load('allsam2.pt')}; IN['f2'] = torch.load('fresh2_words.pt'); g2 = torch.load('group_fresh2.pt'); at = {i: j for j, i in enumerate(g2['ids'])}; IN['f2'].update(X=g2['X'][[at[i] for i in IN['f2']['ids']]], det=[g2['det'][i] for i in IN['f2']['ids']]); PA, WT = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)], torch.tensor([1., 1., -.5, -.5, -.5, -.5], device=dev, dtype=torch.float64)
def iou(a, b): w = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1); A, B = [(q[:, 2:] - q[:, :2]).prod(-1) for q in (a, b)]; return w / (A[:, None] + B[None] - w).clamp(min=1e-9)
def regs(I, pool):
    l = I['box'] if pool == 'labelled' else [torch.cat([d.float(), SAM[i][:38 if pool == '38' else None].float()]) for i, d in zip(I['ids'], I['det'])]; n, m = len(l), max(map(len, l)); b, v = torch.zeros(n, m, 4), torch.zeros(n, m, dtype=torch.bool)
    for i, q in enumerate(l): b[i, :len(q)], v[i, :len(q)] = q, True
    X = []
    for j in torch.arange(n).split(32): q = b[j].to(dev); a, h = profile(q[..., 1] * L, q[..., 3] * L, L), profile(q[..., 0] * L, q[..., 2] * L, L); w = (a[..., None] * h[..., None, :]).flatten(2) + 1e-6; X.append(F.normalize(torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), I['X'][j].to(dev).float()), dim=-1).flatten(2))
    return torch.cat(X), b.to(dev), v.to(dev)
def model(c, a, s): z = torch.load(f'{CK}/comb_{c}/{a}_s{s}.pt', map_location=dev)['model']; M = Joint(IN['nn'], IN['nt'], a).to(dev); M.load_state_dict(z); return M.eval()
@torch.no_grad()
def run(M, I, R, k):
    """right or wrong per item, and the kept regions"""
    out, keep, (X, Bx, V) = [], [], R; n = len(X)
    for j in torch.arange(n, device=dev).split(16):
        x, b, v = X[j], Bx[j], V[j]; nn_, pr = I['noun'][j.cpu()].to(dev), I['pred'][j.cpu()].to(dev); z = torch.cat([x, (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1); h, g = M.h(z), M.g(z)[..., 0]
        if k:
            w = torch.cat([nn_[:, :1, 0], nn_[:, :, 1]], 1); u = (torch.einsum('bmd,bwd->bwm', h, M.E(w)) + g[:, None]).masked_fill(~v[:, None], -1e9); t = u.topk(min(k, u.shape[2]), 2).indices; v = torch.zeros_like(v).scatter_(1, t.flatten(1), True) & v
        S = [torch.logsumexp(M(x, b, v, nn_[:, f], pr[:, f]).double(), 2) for f in range(4)]; base = ((h * M.E(nn_[:, 0, 0])[:, None]).sum(-1) + g).double(); d = torch.stack([torch.logsumexp((S[a] + S[c] - base).masked_fill(~v, -1e9), 1) for a, c in PA], 1); d = d @ WT if 'w' not in I else (d * I['w'].to(dev)[j]).sum(1); out.append((d > 1e-6).double() + .5 * (d.abs() <= 1e-6)); keep.append(v)
    return torch.cat(out).cpu(), torch.cat(keep)
def cover(I, R, v):
    q, o = [], []
    for i, t in enumerate(I['box']): b = R[1][i][v[i]]; c = (iou(t.to(dev), b).max(1).values >= .5).float() if len(b) else torch.zeros(len(t), device=dev); q.append(c[:-4]); o.append(c[-4:])
    return torch.cat(q).mean().item(), torch.cat(o).mean().item(), v.sum(1).float().mean().item()
def ci(x): J = torch.randint(len(x), (10000, len(x)), generator=torch.Generator().manual_seed(0)); q = torch.cat([x[j].mean(1) for j in J.split(1000)]).quantile(torch.tensor([.025, .975]).double()); return x.mean().item(), q[0].item(), q[1].item()
f = lambda m: '%+.3f [%+.3f, %+.3f]' % m
def sweep(I, pools, cells, t):
    T = {}
    for p in pools:
        R = regs(I, p)
        for c in cells:
            for a in 'CJ': T[c, p, a] = torch.stack([run(model(c, a, s), I, R, 0)[0] for s in range(3)]).mean(0)
            print(f"{t} {c} pool {p:8s} C {T[c, p, 'C'].mean():.3f} J {T[c, p, 'J'].mean():.3f} J - C {f(ci(T[c, p, 'J'] - T[c, p, 'C']))}", flush=True)
    return T
FL = os.environ.get('FL_ITEMS')   # default off. Set to fresh2_items_fl.json: score D_fl over 'alts_fl' on the 953 items only (regroup_fl.py)
if FL:
    import sys as _s; _s.path.insert(0, HERE); from regroup_fl import fl_subset
    assert not os.path.exists('dis_out_fl.pt'); n = sweep(fl_subset(IN['f2'], FL), ('all', '38', 'labelled'), ('Um', 'Us', 'Ux'), '953-FL'); torch.save(dict(f2=n), 'dis_out_fl.pt'); print('DIS MARKS FL DONE'); _s.exit(0)
o = sweep(IN['old'], ('all', '38', 'labelled'), ('Um', 'Us', 'Ux'), 'OLD'); assert abs(o['Um', 'all', 'J'].mean() - .608) < .003; c = max(('Us', 'Ux'), key=lambda c: o[c, 'all', 'J'].mean().item()); print('CHOSEN', c)
n = sweep(IN['f2'], ('all', '38', 'labelled'), ('Um', c), '953'); assert abs(n['Um', '38', 'J'].mean() - .549) < .005 and abs(n['Um', 'labelled', 'J'].mean() - .791) < .004; torch.save(dict(old=o, f2=n, chosen=c), 'dis_out.pt')
a, b = ci(n[c, 'all', 'J'] - n['Um', 'all', 'J']), ci(n[c, 'labelled', 'J'] - n['Um', 'labelled', 'J']); print('MARK 1, all automatic regions, J minus Um-J, needs +.05 and lower > 0:', f(a), 'PASS' if a[0] >= .05 and a[1] > 0 else 'MISS'); print('MARK 2, labelled boxes, J minus Um-J, needs >= -.03:', f(b), 'PASS' if b[0] >= -.03 else 'MISS'); print('J - C, all automatic regions:', f(ci(n[c, 'all', 'J'] - n[c, 'all', 'C'])), '| 12 + 38, J minus Um-J', f(ci(n[c, '38', 'J'] - n['Um', '38', 'J']))); print('DIS MARKS DONE')
