"""Coverage of the caption's objects by SAM regions; every choice made on the dev photos.  cover.py <dir> <model>  -> <dir>/cover_<model>.json"""
import sys, json, itertools, time, numpy as np, torch
R, name = sys.argv[1:3]; I = torch.load(R + '/items.pt'); REG = torch.load(f'{R}/reg_{name}.pt', weights_only=False); KS = (12, 25, 50, 10 ** 6); t0 = time.time(); ar = lambda b: np.clip(b[..., 2:] - b[..., :2], 0, None).prod(-1)
def iou(a, b): q = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None).prod(-1); return q / np.clip(ar(a)[:, None] + ar(b)[None] - q, 1e-9, None)
FILT = dict(loose=(.7, .85), mid=(.8, .9), default=(.88, .95)); RANK = ('iou', 'stab', 'votes', 'area', 'mix')
def prep(d):
    out = []
    for k, c in enumerate(d['coco'].tolist()):
        r = REG[c]; b = r['box'].numpy(); q = iou(b, b); v = (q >= .8).sum(1).astype(float); a = ar(b); it = (d['inv'] == k).nonzero().flatten().numpy(); D = d['det'][k][d['dmask'][k]].numpy(); T = d['tb'][it].numpy().reshape(-1, 4)
        bin_ = np.digitize(a, (.01, .05, .2)); out.append(dict(b=b, q=q.astype(np.float16), s=r['iou'].numpy(), st=r['stab'].numpy(), v=v, a=a, bin=bin_, it=it, D=D, qD=iou(b, D) if len(D) else np.zeros((len(b), 0)), T=T, tb_=iou(T, b), tD=iou(T, D) if len(D) else np.zeros((len(T), 0))))
    return out
def order(p, f, th, rk):
    ok = (p['s'] > FILT[f][0]) & (p['st'] > FILT[f][1]); base = p['v'] + p['s']; sc = dict(iou=p['s'], stab=p['st'], votes=base, area=p['a'], mix=base)[rk]; o = [i for i in np.argsort(-sc, kind='stable') if ok[i]]
    if rk == 'mix':                                                                     # one from each size class in turn, most agreed-on first
        g = [[i for i in o if p['bin'][i] == b] for b in range(4)]; o = [x for t in itertools.zip_longest(*g) for x in t if x is not None]
    return o
def pick(p, f, th, rk, det, cap):
    """IoU of the true boxes [2n] with the kept regions, in rank order; detector boxes first"""
    o = order(p, f, th, rk); dead = (p['qD'] >= th).any(1) if det and p['D'].size else np.zeros(len(p['b']), bool); kp = []
    for i in o:
        if dead[i]: continue
        kp.append(i); dead |= p['q'][i] >= th
        if len(kp) == cap: break
    t = p['tb_'][:, kp]; return np.concatenate([p['tD'], t], 1) if det else t
def score(P, n, cfg, ks=KS):
    one, both = np.zeros((len(ks), n, 2)), np.zeros((len(ks), n)); cnt = []
    for p in P:
        t = pick(p, *cfg, max(ks)); cnt.append(t.shape[1])
        for a, K in enumerate(ks):
            q = t[:, :K]
            if q.shape[1]: m, j = q.max(1).reshape(-1, 2), q.argmax(1).reshape(-1, 2); one[a, p['it']] = m >= .5; both[a, p['it']] = (m >= .5).all(1) & (j[:, 0] != j[:, 1])
    return one, both, np.mean(cnt)
def boot(x, cl): u, iv = np.unique(cl, return_inverse=True); s, c = np.bincount(iv, x), np.bincount(iv); j = np.random.default_rng(0).integers(len(u), size=(4000, len(u))); t = s[j].sum(1) / c[j].sum(1); return [round(float(v), 3) for v in (x.mean(), *np.quantile(t, (.025, .975)))]
dv, te = I['dev'], I['test']; P = prep(dv); nd = len(dv['inv']); res = {}
for cfg in itertools.product(FILT, (.5, .7, .85), RANK, (False, True)): o, b, c = score(P, nd, cfg, (50,)); res[cfg] = (b.mean(), o.mean(), c)
top = sorted(res, key=lambda k: -res[k][0]); print(f'dev: {nd} items, {time.time() - t0:.0f}s; best settings (filter, overlap, rank, + detector): both@50 / one@50 / regions'); [print('  ', k, '%.3f / %.3f / %.0f' % res[k]) for k in top[:6]]; print('   worst', top[-1], '%.3f' % res[top[-1]][0])
alone = next(k for k in top if not k[3]); wdet = next(k for k in top if k[3]); chosen = top[0]
# fixed layout: 50 windows, greedy on the dev boxes
W = I['windows'].numpy(); qd = iou(dv['tb'].reshape(-1, 4).numpy(), W) >= .5; got = np.zeros(len(qd), bool); fx = []
for _ in range(50): j = int((qd & ~got[:, None]).sum(0).argmax()); fx.append(j); got |= qd[:, j]
del P; Pt = prep(te); n = len(te['inv']); cl = te['cl'].numpy(); rl = te['reliable'].numpy(); size = ar(te['tb'].numpy()); BINS = ((0, .01), (.01, .05), (.05, .2), (.2, 1.01)); J = dict(model=name, dev_choice=chosen, dev=[(k, res[k]) for k in top]); by = lambda o: ' '.join(f'{o[(size >= a) & (size < b)].mean():.3f}' for a, b in BINS)
print(f'\nTEST {n} items, {len(te["coco"])} photos. one = object covered, both = both by different regions; sizes <1%, 1-5%, 5-20%, >20% of the photo, n', [int(((size >= a) & (size < b)).sum()) for a, b in BINS])
def line(nm, o, b): J[nm] = dict(one=float(o.mean()), both=boot(b, cl), both_reliable=float(b[rl].mean()), size=by(o)); print(f'{nm:44s} one {o.mean():.3f}  both {b.mean():.3f} {J[nm]["both"][1:]}  reliable {b[rl].mean():.3f} | by size {by(o)}', flush=True)
def fixed(Q, m): v, j = np.where(m, Q, 0).max(-1), np.where(m, Q, 0).argmax(-1); return v >= .5, ((v >= .5).all(1) & (j[:, 0] != j[:, 1])).astype(float)
T = te['tb'].reshape(-1, 4).numpy(); qw = iou(T, W).reshape(n, 2, -1); qD = np.stack([iou(te['tb'][i].numpy(), te['det'][te['inv'][i]].numpy()) for i in range(n)]); mD = te['dmask'][te['inv']].numpy()[:, None].repeat(2, 1); on = lambda k: np.ones((n, 2, k), bool)
line('12 detector boxes', *fixed(qD, mD)); line('12 boxes + 291 windows', *fixed(np.concatenate([qD, qw], -1), np.concatenate([mD, on(len(W))], -1))); line('50 fixed windows (control)', *fixed(qw[..., fx], on(50))); line('12 boxes + 38 fixed windows (control)', *fixed(np.concatenate([qD, qw[..., fx[:38]]], -1), np.concatenate([mD, on(38)], -1)))
keep = {}
for nm, cfg in (('SAM', alone), ('SAM + 12 boxes', wdet), ('SAM default settings', ('default', .7, 'iou', False))):
    o, b, c = score(Pt, n, cfg); keep[cfg] = b; print(f'-- {nm} {cfg}{" = CHOSEN on dev" if cfg == chosen else ""}: {c:.0f} regions per photo')
    for a, K in enumerate(KS): line(f'{nm}, {K if K < 1e6 else "all"} regions', o[a], b[a])
b = keep[chosen][2]; r = boot(b, cl); J['primary'] = r; ctl = fixed(np.concatenate([qD, qw[..., fx[:38]]], -1), np.concatenate([mD, on(38)], -1))[1] if chosen[3] else fixed(qw[..., fx], on(50))[1]; print(f'\nPRIMARY both@50, chosen setting: {r[0]} {r[1:]}  needed .40 -> {"PASS" if r[0] >= .4 else "FAIL"} | minus fixed windows at the same count {boot(b - ctl, cl)} | minus detector {boot(b - fixed(qD, mD)[1], cl)}')
json.dump(J, open(f'{R}/cover_{name}.json', 'w'), indent=1, default=str); print('COVER DONE', name, f'{time.time() - t0:.0f}s')
