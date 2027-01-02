"""Um diagnostics on the 953 fresh2 (DEV) items: J, wrong-image W (8 shifts), prior-subtracted J*, predicate-repeat strata,
within-item prior-subtracted direction, per-item SDs.  um_diag.py <out dir with comb_Um, comb_Us, joint>   (cwd = comb/f2)
Writes um_diag_953.pt (new file, 'xb') and prints a JSON summary line 'SUMMARY {...}'."""
import ast, json, os, sys, time, types, torch, torch.nn as nn, torch.nn.functional as F
dev, L, K = 'cuda', 28, types.SimpleNamespace(NEG=-1e4); CK = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); FL = os.environ.get('FL_ITEMS'); OUTF = 'um_diag_953_fl.pt' if FL else 'um_diag_953.pt'   # FL_ITEMS (default off): fresh2_items_fl.json, D_fl over 'alts_fl'
assert not os.path.exists(OUTF), OUTF
def take(f, name): s = open(f'{HERE}/{f}').read(); n = [x for x in ast.parse(s).body if getattr(x, 'name', '') == name]; exec(ast.get_source_segment(s, n[0]), globals())
take('joint.py', 'Joint'); take('mask.py', 'cut'); take('mask.py', 'profile')
IN, SAM = torch.load('shortlist_in.pt'), {**torch.load('allsam.pt'), **torch.load('allsam2.pt')}; I = torch.load('fresh2_words.pt'); g2 = torch.load('group_fresh2.pt'); at = {i: j for j, i in enumerate(g2['ids'])}
I.update(X=g2['X'][[at[i] for i in I['ids']]], det=[g2['det'][i] for i in I['ids']])
if FL: sys.path.insert(0, HERE); from regroup_fl import fl_subset; I = fl_subset(I, FL)
N = len(I['ids'])
META = json.load(open('um_diag_meta.json')); REP = torch.tensor([META[str(i)]['rep'] for i in I['ids']], dtype=torch.bool); REPN = torch.tensor([META[str(i)]['repn'] for i in I['ids']], dtype=torch.bool)
ELIG = torch.tensor([META[str(i)]['elig'] for i in I['ids']], dtype=torch.double)
PA, WT = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)], torch.tensor([1., 1., -.5, -.5, -.5, -.5], device=dev, dtype=torch.float64)
SH = [s % N for s in (1, 7, 13, 29, 61, 127, 251, 509)]; assert all(SH)
def regs(I, pool):
    l = I['box'] if pool == 'labelled' else [torch.cat([d.float(), SAM[i][:38 if pool == '38' else None].float()]) for i, d in zip(I['ids'], I['det'])]; n, m = len(l), max(map(len, l)); b, v = torch.zeros(n, m, 4), torch.zeros(n, m, dtype=torch.bool)
    for i, q in enumerate(l): b[i, :len(q)], v[i, :len(q)] = q, True
    X = []
    for j in torch.arange(n).split(32): q = b[j].to(dev); a, h = profile(q[..., 1] * L, q[..., 3] * L, L), profile(q[..., 0] * L, q[..., 2] * L, L); w = (a[..., None] * h[..., None, :]).flatten(2) + 1e-6; X.append(F.normalize(torch.einsum('bmp,bpsd->bmsd', w / w.sum(-1, keepdim=True), I['X'][j].to(dev).float()), dim=-1).flatten(2))
    return torch.cat(X), b.to(dev), v.to(dev)
def model(c, a, s): z = torch.load(f'{CK}/comb_{c}/{a}_s{s}.pt' if c != 'joint' else f'{CK}/joint/{a}_s{s}.pt', map_location=dev)['model']; M = Joint(IN['nn'], IN['nt'], a).to(dev); M.load_state_dict(z); return M.eval()
right = lambda d: (d > 1e-6).double() + .5 * (d.abs() <= 1e-6)
@torch.no_grad()
def run(M, R, perm, bs):
    """text of item j scored on the regions of photo perm[j]: D [N] (float64) and direction score difference [N, 4]"""
    X, Bx, V = R; D, DD = [], []
    for j in torch.arange(N, device=dev).split(bs):
        p = perm[j]; x, b, v = X[p], Bx[p], V[p]; nn_, pr = I['noun'][j.cpu()].to(dev), I['pred'][j.cpu()].to(dev)
        z = torch.cat([x, (b[..., :2] + b[..., 2:]) / 2, b[..., 2:] - b[..., :2]], -1); h, g = M.h(z), M.g(z)[..., 0]; vv = v[:, :, None] & v[:, None]
        P = [M(x, b, v, nn_[:, f], pr[:, f]).double() for f in range(4)]; Q = [M(x, b, v, nn_[:, f].flip(1), pr[:, f]).double() for f in range(4)]
        S = [torch.logsumexp(q, 2) for q in P]; base = ((h * M.E(nn_[:, 0, 0])[:, None]).sum(-1) + g).double()
        d = torch.stack([torch.logsumexp((S[a] + S[c] - base).masked_fill(~v, -1e9), 1) for a, c in PA], 1); D.append(d @ WT if 'w' not in I else (d * I['w'].to(dev)[j]).sum(1))
        sc = lambda q: torch.logsumexp(q.masked_fill(~vv, -1e9).flatten(1), 1)        # log mean over (m, n) up to log|V|^2, which cancels within a photo
        DD.append(torch.stack([sc(P[f]) - sc(Q[f]) for f in range(4)], 1))
    return torch.cat(D).cpu(), torch.cat(DD).cpu()
def ci(x): x = x.double(); J = torch.randint(len(x), (10000, len(x)), generator=torch.Generator().manual_seed(0)); q = torch.cat([x[j].mean(1) for j in J.split(1000)]).quantile(torch.tensor([.025, .975]).double()); return [x.mean().item(), q[0].item(), q[1].item()]
CELLS = [('Um', 'J', ('all', 'labelled', '38')), ('Um', 'C', ('all', 'labelled', '38')), ('Us', 'J', ('all', 'labelled')), ('Us', 'C', ('all', 'labelled')), ('joint', 'J', ('all', 'labelled'))]
RAW, T0 = {}, time.time(); ident = torch.arange(N, device=dev); PERMS = [ident] + [(ident + s) % N for s in SH]
POOLS = {p: regs(I, p) for p in ('all', 'labelled', '38')}; print('regions per photo', {p: (r[2].sum(1).float().mean().item(), r[2].shape[1]) for p, r in POOLS.items()}, flush=True)
for c, a, pools in CELLS:
    if not os.path.exists(f'{CK}/comb_{c}/{a}_s0.pt' if c != 'joint' else f'{CK}/joint/{a}_s0.pt'): print('MISSING', c, a, flush=True); continue
    for s in range(3):
        M = model(c, a, s)
        for p in pools:
            bs = 8 if p == 'all' else 32; out = [run(M, POOLS[p], pm, bs) for pm in PERMS]
            RAW[c, a, p, s] = dict(D=torch.stack([o[0] for o in out]), DD=torch.stack([o[1] for o in out]))   # [9, N], [9, N, 4]; index 0 = own photo
            print(f'{c} {a} s{s} {p:8s} J {right(out[0][0]).mean():.3f} W1 {right(out[1][0]).mean():.3f}  t={time.time() - T0:.0f}s', flush=True)
    torch.save(dict(RAW=RAW, ids=I['ids'], SH=SH), 'um_diag_fl_part.pt' if FL else 'um_diag_part.pt')
# per-item statistics (seed means)
def stats(c, a, p):
    r = [RAW[c, a, p, s] for s in range(3)]; Dm = lambda t: t['D'][1:].mean(0)
    J = torch.stack([right(t['D'][0]) for t in r]).mean(0); W = torch.stack([right(t['D'][1:]).mean(0) for t in r]).mean(0); W1 = torch.stack([right(t['D'][1]) for t in r]).mean(0)
    Js = torch.stack([right(t['D'][0] - Dm(t)) for t in r]).mean(0)
    dfs = lambda t: right(t['DD'][0] - t['DD'][1:].mean(0)); dfr = lambda t: right(t['DD'][0])
    ne = ELIG.sum(1); ok = ne > 0
    dirs = torch.stack([(dfs(t) * ELIG).sum(1) / ne.clamp(min=1) for t in r]).mean(0); dirr = torch.stack([(dfr(t) * ELIG).sum(1) / ne.clamp(min=1) for t in r]).mean(0)
    dirw = torch.stack([(right(t['DD'][1:]).mean(0) * ELIG).sum(1) / ne.clamp(min=1) for t in r]).mean(0)
    return dict(J=J, W=W, W1=W1, Jstar=Js, JmW=J - W, dir=dirs, dir_raw=dirr, dir_wrong=dirw, dir_ok=ok)
ST, SUM = {}, dict(N=N, n_rep=int(REP.sum()), n_repn=int(REPN.sum()), n_dir_items=int((ELIG.sum(1) > 0).sum()), n_dir_facts=int(ELIG.sum()))
for (c, a, p, s) in RAW:
    if s or (c, a, p) in ST: continue
    st = ST[c, a, p] = stats(c, a, p); e = {}
    for k, x in st.items():
        if k == 'dir_ok': continue
        y = x[st['dir_ok']] if k.startswith('dir') else x; e[k] = dict(mean=y.mean().item(), sd=y.std().item(), n=len(y), ci=ci(y) if k in ('J', 'Jstar', 'dir', 'JmW') else None)
        if k in ('J', 'W', 'Jstar', 'JmW'): e[k].update(rep=x[REP].mean().item(), norep=x[~REP].mean().item(), rep_sd=x[REP].std().item(), norep_sd=x[~REP].std().item())
    SUM[f'{c}/{a}/{p}'] = e
PAIRS = [(('Um', 'J'), ('Us', 'J')), (('Um', 'J'), ('Um', 'C')), (('Us', 'J'), ('Us', 'C')), (('Um', 'J'), ('joint', 'J'))]
for (x1, x2) in PAIRS:
    for p in ('all', 'labelled'):
        if (*x1, p) not in ST or (*x2, p) not in ST: continue
        for k in ('J', 'Jstar', 'dir', 'W'):
            u, v = ST[(*x1, p)][k], ST[(*x2, p)][k]
            if k == 'dir': ok = ST[(*x1, p)]['dir_ok']; u, v = u[ok], v[ok]
            d = u - v; SUM[f'PAIR {x1[0]}{x1[1]}-{x2[0]}{x2[1]}/{p}/{k}'] = dict(mean=d.mean().item(), sd=d.std().item(), corr=torch.corrcoef(torch.stack([u, v]))[0, 1].item(), ci=ci(d), n=len(d))
for c, a in (('Um', 'J'), ('Um', 'C')):
    if (c, a, 'labelled') in ST:
        for k in ('J', 'Jstar', 'dir'):
            u, v = ST[c, a, 'labelled'][k], ST[c, a, 'all'][k]
            if k == 'dir': ok = ST[c, a, 'all']['dir_ok']; u, v = u[ok], v[ok]
            d = u - v; SUM[f'PAIR {c}{a} labelled-all/{k}'] = dict(mean=d.mean().item(), sd=d.std().item(), corr=torch.corrcoef(torch.stack([u, v]))[0, 1].item(), ci=ci(d), n=len(d))
# checks: reproduce known Um numbers (dis_marks / photo_map 3.2)
CHK = dict(Um_J_all=SUM['Um/J/all']['J']['mean'], Um_J_38=SUM['Um/J/38']['J']['mean'], Um_J_lab=SUM['Um/J/labelled']['J']['mean'], Um_C_38=SUM['Um/C/38']['J']['mean'], Um_J_38_W1=SUM['Um/J/38']['W1']['mean'])
SUM['CHECK'] = CHK; print('CHECK', json.dumps(CHK), flush=True)
with open(OUTF, 'xb') as fh: torch.save(dict(RAW=RAW, ST=ST, SUM=SUM, ids=I['ids'], SH=SH, REP=REP, REPN=REPN, ELIG=ELIG), fh)
print('SUMMARY', json.dumps(SUM), flush=True); print('UMDIAG DONE', f'{time.time() - T0:.0f}s')
