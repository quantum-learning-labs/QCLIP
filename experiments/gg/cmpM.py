"""Marks of job 2 (C64) and job 3 stage 1 (F) of reports/2026-12-25_gg_all_directions_plan.md.  CPU, reads stored scores only.     cmpM.py
Intervals are 95%.  Attributes: photos resampled, seeds averaged (cmpX.py).  COCO5k: photo bootstrap of the stored ranks plus the seed spread.  Validation nats: seed spread only (no per-photo values are stored)."""
import os, json, math, torch
O, R = 'out/gg/board/', 'out/gg/runs/'; NAME = dict(g2='G2', gd='GD', c64='C64', pf='F', c128='C128', sreg='S', c256='C256'); ATT = ('aro_att', 'sc_swap_atribute')
win = lambda d: (d > 0).float() + .5 * (d == 0).float()
f = lambda t, n=3: f'%+.{n}f [%+.{n}f, %+.{n}f]' % tuple(t)
runs = {p: [q for s in range(3) if os.path.exists(R + (q := f'{p}_e30d{dict(c128=128, c256=256).get(p, 64)}_s{s}') + '/results.json')] for p in NAME}
print('finished runs', {NAME[p]: len(r) for p, r in runs.items()})
if os.path.exists(R + 'PF_STOPPED.txt'): print(open(R + 'PF_STOPPED.txt').read().strip())


def resample(x, photo, seed, n=4000):
    """photo-clustered bootstrap of the mean of x -> [n]"""
    u, inv = torch.unique(photo, return_inverse=True); g = torch.Generator().manual_seed(seed); out = []
    s, c = torch.zeros(len(u)).index_add_(0, inv, x), torch.zeros(len(u)).index_add_(0, inv, torch.ones(len(x)))
    for _ in range(n // 200): j = torch.randint(len(u), (200, len(u)), generator=g); out.append(s[j].sum(1) / c[j].sum(1))
    return torch.cat(out)
def interval(parts, seed=1, q=.025):
    """mean of several item means [(x, photo)]: every part is resampled on its own (different photo sets or different items)"""
    b = sum(resample(x, i, seed + k) for k, (x, i) in enumerate(parts)) / len(parts); return sum(x.mean().item() for x, _ in parts) / len(parts), b.quantile(q).item(), b.quantile(1 - q).item()


# ------------------------------------------------------------------------------------------------------------------------------ attributes
T = {q: torch.load(f'{O}text2_{q}.pt', weights_only=False) for r in runs.values() for q in r if os.path.exists(f'{O}text2_{q}.pt')}
blind = [torch.load(f'{O}text2_blind_e30_s{s}.pt', weights_only=False) for s in range(4)]
IMG = {k: T['gd_e30d64_s0'][k]['img'] for k in ATT}; MISLEAD = {k: torch.stack([b[k]['true'] for b in blind]).mean(0) < 0 for k in ATT}      # text-only prior prefers the wrong caption
def control(p, k): return torch.stack([win(T[q][k]['true'][None] - T[q][k]['other']).mean(0) for q in runs[p] if q in T]).mean(0)      # share of 3 wrong photos beaten by the right one, mean of the seeds
have = [p for p in NAME if any(q in T for q in runs[p])]; CT = {p: {k: control(p, k) for k in ATT} for p in have}
halves = lambda y: [(y(k)[m], IMG[k][m]) for k in ATT for m in (MISLEAD[k], ~MISLEAD[k])]
print('\nattribute controls (right photo beats a wrong photo): ARO-Att, swap-attribute, mean | balanced: mean of the words-mislead and words-right halves (mislead, right per test)')
for p in have:
    a = [CT[p][k].mean().item() for k in ATT]; h = [x.mean().item() for x, _ in halves(lambda k: CT[p][k])]
    print(f'  {NAME[p]:4s} {a[0]:.3f} {a[1]:.3f} {sum(a) / 2:.3f} | {sum(h) / 4:.3f} ({h[0]:.3f} {h[1]:.3f}; {h[2]:.3f} {h[3]:.3f})')
OLD = dict(g2=(.558, .583, .568), gd=(.663, .663, .644))      # reported before this plan
for p, o in OLD.items(): assert all(abs(CT[p][k].mean().item() - x) < .0006 for k, x in zip(ATT, o)) and abs(sum(x.mean().item() for x, _ in halves(lambda k: CT[p][k])) / 4 - o[2]) < .0006, f'{p} does not reproduce the reported controls'
print('  (G2 and GD reproduce the reported .558/.583/.568 and .663/.663/.644)')
def d_att(a, b, q=.025): return interval([(CT[a][k] - CT[b][k], IMG[k]) for k in ATT], q=q)
def d_bal(a, b): return interval(halves(lambda k: CT[a][k] - CT[b][k]), seed=11)


# ------------------------------------------------------------------------------------------------------------------------------ COCO5k
JS = {}
for h in sorted(os.listdir(O)):
    if h.startswith('coco_') and h.endswith('.json'): JS.update({q: v for q, v in json.load(open(O + h)).items() if 'alone' in v})
def ranks(q):
    """0-based ranks of one run, written by board.py coco, or (G2, GD, alone only) by dials.py at its unchanged setting"""
    if os.path.exists(f'{O}ranks_{q}.pt'): return torch.load(f'{O}ranks_{q}.pt')
    if os.path.exists(f'out/gg/dials/test_{q}_today.pt'): r = torch.load(f'out/gg/dials/test_{q}_today.pt', weights_only=False); return dict(alone=(r['alone']['t2i'], r['alone']['i2t']), t2i_photo=r['ci'], i2t_photo=r['alone']['photo'])
RK = {q: r for p in runs for q in runs[p] if (r := ranks(q))}
hits = lambda r: torch.stack([(r < k).float() for k in (1, 5, 10)]).sum(0) * 100                          # a query's share of R@1 + R@5 + R@10
for q, r in RK.items():
    for k in {'alone', 'fused'} & set(r): assert abs(hits(r[k][0]).mean() + hits(r[k][1]).mean() - JS[q][k]['rsum']) < .11, f'ranks of {q} do not match its score file'
def seeds(p, k): return torch.tensor([JS[q][k]['rsum'] for q in runs[p] if q in JS])
def d_coco(a, b, k):
    """difference of seed means; standard error = photos (paired bootstrap of the ranks) and seeds (spread of the runs) added in squares"""
    x, y = seeds(a, k), seeds(b, k); d = (x.mean() - y.mean()).item(); v = [z.var().item() / len(z) if len(z) > 1 else float('nan') for z in (x, y)]
    if not all(k in RK.get(q, ()) for p in (a, b) for q in runs[p]): se = float('nan')
    else:
        part = lambda i: torch.stack([hits(RK[q][k][i]) for q in runs[a]]).mean(0) - torch.stack([hits(RK[q][k][i]) for q in runs[b]]).mean(0)
        r = RK[runs[a][0]]; se = (resample(part(0), r['t2i_photo'], 5) + resample(part(1), r['i2t_photo'], 5)).std().item()      # same seed = the same photos in both directions
    h = 1.96 * math.sqrt(sum(v) + se ** 2); return (d, d - h, d + h), f'(error: photos {se:.1f}, seeds {math.sqrt(sum(v)):.1f})'
scored = [p for p in NAME if len(seeds(p, 'alone'))]; print('\nCOCO5k rsum: alone | with CLIP B/32')
for p in scored: print(f'  {NAME[p]:4s} {seeds(p, "alone").mean():.1f} ({" ".join("%.1f" % x for x in seeds(p, "alone"))}) | {seeds(p, "fused").mean():.1f} ({" ".join("%.1f" % x for x in seeds(p, "fused"))})')
if not all(q in RK for p in ('g2', 'gd') for q in runs[p]): print('  ranks of G2 / GD missing: run dials.sh gd g2 (or board.py coco) for the photo part of the intervals')


# ------------------------------------------------------------------------------------------------------------------------------ validation nats
VAL = {p: torch.tensor([json.load(open(f'{R}{q}/results.json'))['val_ll'] for q in r]) for p, r in runs.items() if r}; print('\nvalidation log-likelihood, nats per caption')
for p, v in VAL.items(): print(f'  {NAME[p]:4s} {v.mean():.3f} ({" ".join("%.3f" % x for x in v)})')
def d_val(a, b):
    x, y = VAL[a], VAL[b]; d = (x.mean() - y.mean()).item()
    h = 2.776 * math.sqrt(x.var().item() / len(x) + y.var().item() / len(y)) if min(len(x), len(y)) > 1 else float('nan'); return d, d - h, d + h      # t, 4 degrees of freedom


# ------------------------------------------------------------------------------------------------------------------------------ marks
def mark(text, value, ok, limit=0.):
    """a mark whose limit could not be computed (nan) is open, not missed"""
    ok = None if math.isnan(limit) else ok; print(f'  {"OPEN" if ok is None else "PASS" if ok else "MISS"}  {text}: {value}'); return ok
def verdict(p, oks):
    n = sum(q in T and q in JS for q in runs[p]); print(f'  VERDICT {NAME[p]}: ' + ('MISS' if False in oks else 'OPEN' if None in oks else 'PASS') + ('' if n == 3 else f'   PARTIAL, {n} of 3 seeds: not the planned test'))
if 'c64' in have and 'c64' in scored:
    print('\nJOB 2, C64'); (co, e), a, b = d_coco('c64', 'g2', 'alone'), d_att('c64', 'gd'), d_bal('c64', 'gd')
    verdict('c64', [mark('(a) attributes C64 - GD, lower limit > -.025', f(a), a[1] > -.025), mark('(b) COCO5k alone C64 - G2, lower limit > -6', f(co, 1) + ' ' + e, co[1] > -6, co[1]), mark('guard: balanced control C64 - GD > -.025', f(b), b[0] > -.025)])
    print('  reported only: attributes C64 - G2', f(d_att('c64', 'g2')), '| COCO5k alone C64 - GD', f(d_coco('c64', 'gd', 'alone')[0], 1), '| with CLIP C64 - G2', f(d_coco('c64', 'g2', 'fused')[0], 1), '| nats C64 - G2', f(d_val('c64', 'g2')), 'C64 - GD', f(d_val('c64', 'gd')))
if 'pf' in have and 'pf' in scored:
    print('\nJOB 3 STAGE 1, F.  PROVISIONAL: raw scores on both sides; the plan asks for the same calibration rule (stage 0 dials), and F has a floor built in (failed read -> default word) that raw GD lacks'); (co, e), a, v = d_coco('pf', 'gd', 'alone'), d_att('pf', 'gd'), d_val('pf', 'gd')
    verdict('pf', [mark('validation nats F - GD >= -.30', f(v), v[0] >= -.30), mark('COCO5k alone F - GD >= -5', f(co, 1) + ' ' + e, co[0] >= -5), mark('attributes F - GD >= -.01', f(a), a[0] >= -.01)])
    print('  reported only: balanced control F - GD', f(d_bal('pf', 'gd')), '| with CLIP F - GD', f(d_coco('pf', 'gd', 'fused')[0], 1))
for p in ('c128', 'sreg'):      # follow-up of job 2: two tries at the same marks, so (a) uses a 97.5% interval (two-sided .025)
    if p in have and p in scored:
        n = NAME[p]; print(f'\nJOB 2 FOLLOW-UP, {n}'); (co, e), a, b = d_coco(p, 'g2', 'alone'), d_att(p, 'gd', .0125), d_bal(p, 'gd')
        verdict(p, [mark(f'(a) attributes {n} - GD, lower limit (97.5% interval) > -.025', f(a), a[1] > -.025), mark(f'(b) COCO5k alone {n} - G2, lower limit > -6', f(co, 1) + ' ' + e, co[1] > -6, co[1]), mark(f'guard: balanced control {n} - GD > -.025', f(b), b[0] > -.025)])
        print(f'  reported only: attributes {n} - C64', f(d_att(p, 'c64')), f'| COCO5k alone {n} - C64', f(d_coco(p, 'c64', 'alone')[0], 1), f'| with CLIP {n} - C64', f(d_coco(p, 'c64', 'fused')[0], 1), f'| nats {n} - C64', f(d_val(p, 'c64')))
if {'c128', 'sreg'} <= set(have): a = d_att('sreg', 'c128'); mark('split, not size: attributes S - C128, lower limit > 0', f(a), a[1] > 0)
print('CMPM DONE')
