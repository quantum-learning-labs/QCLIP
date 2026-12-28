"""Statistics of the full natural-pairs test; rules fixed in the plan before scoring.  Mean over descriptions; intervals: sandwich over all pairs of items that share a photo or a noun, plus the spread between seeds.
   vgx_report.py sim | check | main      check looks at the old photos only"""
import json, math, os, sys, torch, numpy as np, scipy.sparse as sp; O = 'out/gg/vgx/'; CE = O + 'cells/'
class Test:
    def __init__(s, q, use=None):
        s.q, n = q, len(q); s.keep = np.ones(n, bool) if use is None else np.asarray(use, bool); ids = {}; r, c = [], []
        for i, x in enumerate(q):
            for k in (('p', x['a']), ('p', x['b']), ('n', x['n'][0]), ('n', x['n'][1])): r.append(i); c.append(ids.setdefault(k, len(ids)))
        A = sp.csr_matrix((np.ones(len(r)), (r, c)), (n, len(ids))); s.S = (A @ A.T > 0).astype(float).tocsr(); s.g = np.unique([x['g'] for x in q], return_inverse=True)[1]
    def est(s, V, sub=None, U=None):
        """V [seeds, items] (minus U [seeds, items], paired by item): mean, low, high.  Seeds of V and U are independent runs"""
        k = s.keep & (np.ones(len(s.q), bool) if sub is None else sub); g = np.unique(s.g[k], return_inverse=True)[1]; w = 1 / (np.bincount(g)[g] * (g.max() + 1)); v = V[:, k]; d = v.mean(0) - (U[:, k].mean(0) if U is not None else 0); m = (w * d).sum(); e = w * (d - m); var = max(e @ (s.S[k][:, k] @ e), (e * e).sum())
        for z in (v, U[:, k] if U is not None else v[:1]): var += (z @ w).var(ddof=1) / len(z) if len(z) > 1 else 0
        h = 1.96 * math.sqrt(var); return [float(m), float(m - h), float(m + h)]
    def slope(s, V, U, hi, lo):
        """(V - U) in subset hi minus the same in subset lo"""
        W = np.zeros(len(s.q))
        for k, sg in ((s.keep & hi, 1), (s.keep & lo, -1)): g = np.unique(s.g[k], return_inverse=True)[1]; W[k] += sg / (np.bincount(g)[g] * (g.max() + 1))
        d = np.nan_to_num(V.mean(0) - U.mean(0)); e = np.zeros(len(d))
        for k in (s.keep & hi, s.keep & lo): e[k] = W[k] * (d[k] - (W[k] * d[k]).sum() / W[k].sum())
        h = 1.96 * math.sqrt(max(e @ (s.S @ e), (e * e).sum()) + sum((z[:, s.keep & (hi | lo)] @ W[s.keep & (hi | lo)]).var(ddof=1) / len(z) for z in (V, U) if len(z) > 1)); m = float((W * d).sum()); return [m, m - h, m + h]
both = lambda c: ((c[..., 0] + c[..., 3] > c[..., 1] + c[..., 2]).float() + .5 * (c[..., 0] + c[..., 3] == c[..., 1] + c[..., 2]).float()).masked_fill(c[..., 0].isnan(), float('nan')).numpy().astype(float)
f3, d3 = (lambda t: '%.3f [%.3f, %.3f]' % tuple(t)), (lambda t: '%+.3f [%+.3f, %+.3f]' % tuple(t))
RD = {'C256': [f'c256_s{s}' for s in range(3)], 'sentence encoder, fair control': [f'caption_reg_s{s}' for s in range(3)], 'sentence encoder + crops': [f'caption_crops_reg_s{s}' for s in range(3)], 'CLIP B/32, best crop per phrase': ['clip_best_crop'], 'who-does-what units, same training': [f'triples_reg_s{s}' for s in range(3)], 'CLIP B/32': ['clip_b32'], 'CLIP B/16': ['clip_b16'], 'CLIP B/32 + B/16': ['clip_both'], 'BLIP (pre-trained on VG text)': ['blip']}
if __name__ == '__main__':
    if sys.argv[1] == 'sim':                                         # coverage of the interval when photos and noun pairs have their own effects, on the real items
        q = json.load(open(O + 'items.json')); rng = np.random.default_rng(0)
        for t in ('colour', 'direction'):
            T = Test(q[t]); ph = sorted({x[k] for x in q[t] for k in 'ab'}); ip = {p: i for i, p in enumerate(ph)}; a, b = (np.array([ip[x[k]] for x in q[t]]) for k in 'ab'); nl = np.unique([x['n'] for x in q[t]], return_inverse=True)[1].reshape(-1, 2); nm = nl.max() + 1; g = T.g; W = 1 / (np.bincount(g)[g] * (g.max() + 1))
            for lab, sp_, sn in (('independent items', 0, 0), ('photo and noun effects', .7, .7)):
                hit = hit0 = 0; wd = []
                for _ in range(400): z = sp_ * (rng.normal(size=len(ph))[a] + rng.normal(size=len(ph))[b]) + sn * rng.normal(size=nm)[nl].sum(1) + rng.normal(size=len(a)); v = (z > 0) - 0. - ((sp_ * (rng.normal(size=len(ph))[a]) + rng.normal(size=len(a))) > 0); m, l, h = T.est(v[None]); hit += l <= 0 <= h; wd.append(h - l); e = W * (v - m); s0 = 1.96 * math.sqrt((e * e).sum()); hit0 += abs(m) <= s0
                print(f'{t:10s} {lab:30s} 95% interval covers the truth {hit / 400:.3f} (ignoring what is shared {hit0 / 400:.3f}), half width {np.mean(wd) / 2:.4f}', flush=True)
        print('SIM DONE'); sys.exit()
    Q = json.load(open(O + 'items.json')); have = lambda n: all(os.path.exists(f'{CE}{f}.pt') for f in RD[n]); C = {n: [torch.load(f'{CE}{f}.pt') for f in RD[n]] for n in RD if have(n)}; print('readers', {n: len(c) for n, c in C.items()})
    if sys.argv[1] == 'check':
        old = {'C256': 'c256_s{}', 'sentence encoder, fair control': 'caption_sum_reg_s{}', 'who-does-what units, same training': 'triples_sum_reg_s{}', 'CLIP B/32': 'clip_b32', 'CLIP B/16': 'clip_b16'}; src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'arr_pairs_ctl.py')).read(); K = {'__name__': 'k', '__file__': os.path.abspath(__file__)}; sys.argv = ['x', 'none']; exec(compile(src[:src.index("if MODE == 'zero':")], 'ctl', 'exec'), K)
        for n, f in old.items():
            for s, c in enumerate(C.get(n, [])):
                P = torch.load(f'{K["CT"]}{f.format(s)}.pt')
                for t in ('colour', 'direction'):
                    a, b, x, y = K['SW'][t].T; o = torch.stack([P[a, x], P[a, y], P[b, x], P[b, y]], -1); w = c['old_' + t][0]; ev = lambda z: z @ torch.tensor([1., -1., -1., 1.]); print(f'{n:36s} seed {s} {t:10s} correlation: cells {np.corrcoef(o.flatten(), w.flatten())[0, 1]:.4f}, evidence {np.corrcoef(ev(o), ev(w))[0, 1]:.4f} | both ways old {np.nanmean(both(o)):.3f} new {np.nanmean(both(w)):.3f}')
        print('CHECK DONE'); sys.exit()
    import gg as G; AX = json.load(open(O + 'aux.json')); D = json.load(open(O + 'drop.json')); row = {int(k): int(v) for k, v in torch.load('data/react/img_vgx.pt', weights_only=False).items()}; S = G.grid_sites('vgx', ('glob',)); wh = torch.load('out/gg/grid/size_vgx.pt').float(); R = {}; gone = set(map(int, D['near_coco'])) | set(D['missing'])
    for t in ('colour', 'direction'):
        q = Q[t]; tw = set(D['twins']); use = np.array([not (x['a'] in gone or x['b'] in gone or x.get('mix') or f'{t} {i}' in tw) for i, x in enumerate(q)]); T = Test(q, use); print(f'\n== {t}: {use.sum()} pairs, {len({x["g"] for x, u in zip(q, use) if u})} descriptions, {len({x[k] for x, u in zip(q, use) if u for k in "ab"})} photos')
        V = {n: np.stack([both(c['new_' + t][0]) for c in cs]) for n, cs in C.items() if not (t == 'direction' and 'best crop' in n)}; hit = np.zeros((len(q), 4)); area = np.zeros((len(q), 4))
        for i, x in enumerate(q):
            if not use[i]: continue
            for j, (p, bb) in enumerate(((x['a'], x['ba'][0]), (x['a'], x['ba'][1]), (x['b'], x['bb'][0]), (x['b'], x['bb'][1]))): r = row[p]; W, H = wh[r].tolist(); v = torch.tensor([bb[0] / W, bb[1] / H, (bb[0] + bb[2]) / W, (bb[1] + bb[3]) / H]).clamp(0, 1); z = S['box'][r][S['mask'][r]]; inter = (torch.minimum(v[2:], z[:, 2:]) - torch.maximum(v[:2], z[:, :2])).clamp(min=0).prod(-1); u = (v[2:] - v[:2]).prod() + (z[:, 2:] - z[:, :2]).prod(-1) - inter; hit[i, j] = (inter / u.clamp(min=1e-9)).max().item() if len(z) else 0; area[i, j] = (v[2:] - v[:2]).prod().item()
        nb = (hit >= .3).sum(1); small = area.min(1); med = np.median(small[use]); subs = {'no object boxed': nb == 0, 'one': nb == 1, 'two or more': nb >= 2, 'smallest object below the median': small < med, 'above': small >= med}
        subs.update({k: np.array(v) for k, v in AX[t].items()})
        if t == 'direction': subs.update({p: np.array([x['p'] == p for x in q]) for p in ('behind', 'under')})
        print('objects with a box: overlap >= .3 %.2f, >= .5 %.2f' % ((hit[use] >= .3).mean(), (hit[use] >= .5).mean()), {k: int((use & m).sum()) for k, m in subs.items()}); base = V.get('C256')
        for n, v in V.items(): R[f'{t} | {n}'] = o = dict(all=T.est(v), seeds=[T.est(z[None])[0] for z in v], **{k: T.est(v, m) for k, m in subs.items()}, **({} if n == 'C256' or base is None else {'C256 minus this': T.est(base, None, v), **{f'C256 minus this, {k}': T.est(base, m, v) for k, m in subs.items()}, 'lead: two or more minus none': T.slope(base, v, subs['two or more'], subs['no object boxed'])})); print(f'\n{n:36s} {f3(o["all"])}  seeds ' + ' '.join('%.3f' % z for z in o['seeds']) + '\n     ' + '  '.join(f'{k} {o[k][0]:.3f}' for k in subs) + ('' if 'C256 minus this' not in o else f'\n     C256 minus this {d3(o["C256 minus this"])}\n     ' + '\n     '.join(f'  {k}: {d3(o["C256 minus this, " + k])}' for k in subs) + f'\n       two or more minus none: {d3(o["lead: two or more minus none"])}'))
        for w, lab in ((1, 'reversed order / converse'), (2, "'a photo of' / 'there is'")):
            for n, cs in C.items():
                if n[:4] == 'BLIP' or n not in V: continue
                v = np.stack([both(c['new_' + t][w]) for c in cs]); R[f'{t} | {n} | wording {w}'] = [T.est(v), T.est(np.stack([both(c['new_' + t][w]) for c in C['C256']]), None, v) if n != 'C256' else None]; print(f'wording {lab:28s} {n:36s} {f3(R[f"{t} | {n} | wording {w}"][0])}')
            fc = C.get('sentence encoder, fair control')
        if fc:                                                        # evidence averaged over the three wordings
            av = lambda cs: np.stack([both(c['new_' + t].mean(0)) for c in cs]); R[f'{t} | wordings averaged'] = z = T.est(av(C['C256']), None, av(fc)); print('wordings averaged: control', f3(T.est(av(fc))), ' C256 minus control', d3(z)); import collections
            top = [n for n, _ in collections.Counter(n for x, u in zip(q, use) if u for n in x['n']).most_common(12)]; z = {n: T.est(base, np.array([n not in x['n'] for x in q]), V['sentence encoder, fair control']) for n in top}; R[f'{t} | leave one noun out'] = z; print('leave one noun out, C256 minus control: from', d3(min(z.values())), 'to', d3(max(z.values())))
        if t == 'colour': T0 = np.array(AX['shortcut'])[None]; print('label-only shortcut (dominant colour with the usually bigger noun):', f3(T.est(T0)), ' similar size', f3(T.est(T0, subs['nouns of similar usual size']))); print('lead per noun, C256 minus fair control:', {n: '%+.3f' % T.est(base, np.array([n in x['n'] for x in q]), V['sentence encoder, fair control'])[0] for n in top}) if fc else None
        if t == 'colour' and os.path.exists(CE + 'words_s0.pt'): z = both(torch.load(CE + 'words_s0.pt')['new_colour'][0]); print('words one by one:', f3(T.est(z[None])))
    json.dump(R, open(O + 'report.json', 'w'), indent=1); print('\nREPORT DONE')
