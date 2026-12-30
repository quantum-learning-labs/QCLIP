"""Why crowding hurts: count or dependence?  (reports/2026-12-30_crowding_theory.md)  crowd.py <dir with the model folders>"""
import ast, json, os, sys, types, torch, torch.nn as nn, torch.nn.functional as F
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
def model(c, a, s): z = torch.load(f'{CK}/{c}/{a}_s{s}.pt', map_location=dev)['model']; M = Joint(IN['nn'], IN['nt'], a).to(dev); M.load_state_dict(z); return M.eval()
I = IN['new']; n = len(I['ids']); FI = {x['i']: x for x in json.load(open('fresh_items.json'))}; WHO = [torch.tensor([[b[0] / x['size'][0], b[1] / x['size'][1], (b[0] + b[2]) / x['size'][0], (b[1] + b[3]) / x['size'][1]] for b in x['who']]).clamp(0, 1) for x in (FI[i] for i in I['ids'])]
XA, BA, VA = regs(I, 'all'); XL, BL, VL = regs(I, 'labelled')
def inter(a, b): return (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
area = lambda b: (b[:, 2:] - b[:, :2]).clamp(min=1e-6).prod(-1)
REL = []                                    # own automatic regions: 2 near-copy of a labelled box, 1 overlaps one (piece or surrounding), 0 neither
for i in range(n): b, t = BA[i], BL[i][VL[i]]; w = inter(b, t); io = w / (area(b)[:, None] + area(t)[None] - w); part = torch.maximum(w / area(b)[:, None], w / area(t)[None]); REL.append(torch.where((io >= .5).any(1), 2, torch.where((part >= .5).any(1), 1, 0)))
REL = torch.stack(REL)
def add(src, K_):
    g = torch.Generator(device=dev).manual_seed(0)
    if src == 'other': j = (torch.arange(n, device=dev) + 1) % n; X, B, ok = XA[j], BA[j], VA[j]
    else: X, B, ok = XA, BA, VA & (REL == dict(overlap=1, apart=0)[src])
    k = (torch.rand(ok.shape, device=dev, generator=g) * ok).topk(K_, 1).indices; e = lambda t: t.gather(1, k.view(n, K_, *[1] * (t.dim() - 2)).expand(-1, -1, *t.shape[2:])); return torch.cat([XL, e(X)], 1), torch.cat([BL, e(B)], 1), torch.cat([VL, e(ok)], 1)
@torch.no_grad()
def run(M, R, beta=1., post=False):
    out, Q = [], []
    for j in torch.arange(n, device=dev).split(16):
        x, b, v = (z[j] for z in R); nn_, pr = I['noun'][j.cpu()].to(dev), I['pred'][j.cpu()].to(dev); z = torch.cat([x, (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1); P = [M(x, b, v, nn_[:, f], pr[:, f]).double() * beta for f in range(4)]
        S = [torch.logsumexp(p, 2) for p in P]; base = ((M.h(z) * M.E(nn_[:, 0, 0])[:, None]).sum(-1) + M.g(z)[..., 0]).double() * beta; d = torch.stack([torch.logsumexp((S[a] + S[c] - base).masked_fill(~v, -1e9), 1) for a, c in PA], 1) @ WT; out.append((d > 1e-6).double() + .5 * (d.abs() <= 1e-6))
        if post:
            for q, i in enumerate(j.tolist()):
                bb = b[q]
                for f in range(4):
                    p = P[f][q].flatten().softmax(0).view(len(bb), -1); r = []
                    for t, m in ((WHO[i][f // 2].to(dev), p.sum(1)), (I['box'][i][-4 + f].to(dev), p.sum(0))): w = inter(bb, t[None])[:, 0]; io = w / (area(bb) + area(t[None]) - w); ok = io >= .5; pc = ~ok & (w / area(bb) >= .7); su = ~ok & ~pc & (w / area(t[None]) >= .7); r += [m[ok].sum(), m[pc].sum(), m[su].sum(), m[~(ok | pc | su)].sum(), ok.any().double()]
                    A = [((lambda w: w / (area(bb) + area(t[None]) - w))(inter(bb, t[None])[:, 0]) >= .5) for t in (WHO[i][f // 2].to(dev), I['box'][i][-4 + f].to(dev))]; Q.append(torch.stack([*r, p[A[0]][:, A[1]].sum()]))
    return torch.cat(out).cpu(), torch.stack(Q).cpu() if post else None
def ci(x): J = torch.randint(len(x), (10000, len(x)), generator=torch.Generator().manual_seed(0)); q = torch.cat([x[j].mean(1) for j in J.split(1000)]).quantile(torch.tensor([.025, .975]).double()); return x.mean().item(), q[0].item(), q[1].item()
f3 = lambda m: '%+.3f [%+.3f, %+.3f]' % m; print('photos', n, 'own regions per photo: near-copies %.1f overlapping %.1f apart %.1f' % tuple(((REL == k) & VA).sum(1).float().mean().item() for k in (2, 1, 0)), flush=True); OUT = {}
for c in ('comb_Um', 'comb_Us', 'joint', 'weak_D2'):
    for a in 'JC' if c == 'comb_Um' else 'J':
        MD = [model(c, a, s) for s in range(3)]; ac = lambda R, be=1.: torch.stack([run(M, R, be)[0] for M in MD]).mean(0); lab = ac((XL, BL, VL)); OUT[c, a, 'lab'] = lab; print(f'{c} {a}: labelled {lab.mean():.3f}', flush=True)
        for src in ('other', 'overlap', 'apart'):
            for K_ in (10, 30, 100): R = add(src, K_); r = ac(R); OUT[c, a, src, K_] = r; print(f'  CURVE {c} {a} + {K_:3d} {src:8s} (really added {(R[2].sum(1) - VL.sum(1)).float().mean():5.1f}): {r.mean():.3f}, change {f3(ci(r - lab))}', flush=True)
        for be in (.5, 1., 2., 4., 8.): r = ac((XA, BA, VA), be); OUT[c, a, 'beta', be] = r; print(f'  BETA {c} {a} all regions, beta {be}: {r.mean():.3f}', flush=True)
        for nm, R in (('labelled', (XL, BL, VL)), ('all', (XA, BA, VA)), ('other 100', add('other', 100))):
            q = run(MD[0], R, post=True)[1]; k = (q[:, 4] > 0) & (q[:, 9] > 0); m = q[k].mean(0); print(f'  POSTERIOR {c} {a} {nm:9s} facts with both regions present {k.double().mean():.2f}: right pair {m[10]:.3f} | subject right {m[0]:.2f} piece {m[1]:.2f} surrounding {m[2]:.2f} elsewhere {m[3]:.2f} | object right {m[5]:.2f} piece {m[6]:.2f} surrounding {m[7]:.2f} elsewhere {m[8]:.2f}', flush=True); OUT[c, a, 'post', nm] = q
torch.save(OUT, 'crowd_out.pt'); print('CROWD DONE')
