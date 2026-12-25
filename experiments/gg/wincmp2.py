"""Window sites vs detector sites (reports/2026-12-24_gg_window_sites.md): paired, image-clustered bootstrap of 3-seed means.  CPU.  H* = two registers (names read content, roles read position)  |  G2 = crops + detector boxes | GD = photo-pass states + detector boxes | GW = + windows"""
import json, torch, os, pickle
O = 'out/gg/board/'; PR = 'out/gg/probe/'; NM = {'G2': 'g2', 'GD': 'gd', 'GW': 'gw', 'HC': 'hc', 'HD': 'hd', 'HW': 'hw'}; win = lambda d: (d > 0).float() + .5 * (d == 0).float(); R = lambda p: [f'{p}_e30d64_s{s}' for s in range(3)]
def boot(x, cl, n=4000):
    u, inv = torch.unique(cl, return_inverse=True); s = torch.zeros(len(u)).index_add_(0, inv, x); c = torch.zeros(len(u)).index_add_(0, inv, torch.ones(len(x))); g = torch.Generator().manual_seed(0)
    b = torch.cat([(lambda r: s[r].sum(1) / c[r].sum(1))(torch.randint(len(u), (200, len(u)), generator=g)) for _ in range(n // 200)]); return '%+.3f [%+.3f, %+.3f]' % (x.mean(), b.quantile(.025), b.quantile(.975))
def show(name, t, cl): print(f'\n{name}  n={len(cl)}\n   ' + ' | '.join('%s %.3f (%s)' % (k, v.mean(), ' '.join('%.3f' % x for x in v.mean(1))) for k, v in t.items()) + '\n   ' + ' | '.join(f'{a}-{b} {boot(t[a].mean(0) - t[b].mean(0), cl)}' for a, b in (('GW', 'G2'), ('GD', 'G2'), ('HC', 'G2'), ('HD', 'HC'), ('HD', 'GD'), ('HW', 'HD'), ('HD', 'G2')) if a in t and b in t))
A = json.load(open(PR + 'whole_gg_e30d64_s0.json')); B = json.load(open(PR + 'whole_gd_e30d64_s0.json')); assert A['img'] == B['img'] and A['pred'] == B['pred']; W = {**A['W'], **B['W']}; Q = {**A['Q'], **B['Q']}
for h in ('hc', 'hd', 'hw'): B = json.load(open(f'{PR}whole_{h}_e30d64_s0.json')); assert A['img'] == B['img']; W.update({k: v for k, v in B['W'].items() if 'clip' not in k}); Q.update(B['Q'])
cl = torch.tensor(A['img']); cov = torch.tensor(A['cov'])
for k, d in (('free', 'PRIMARY direction, whole photo'), ('forced', 'pointer fixed to the best site'), ('true', 'true boxes')):
    t = {n: torch.stack([torch.tensor(W[f'{r}|{k}']) for r in R(p)]) for n, p in NM.items()}; show(d, t, cl)
    if k == 'free': show('   both objects detected', {n: v[:, cov] for n, v in t.items()}, cl[cov]); show('   not both detected', {n: v[:, ~cov] for n, v in t.items()}, cl[~cov]); print('   above chance: ' + ' | '.join(f'{n} {boot(v.mean(0) - .5, cl)}' for n, v in t.items()))
print('\npointer', {n: {q: round(sum(Q[r][q] for r in R(p)) / 3, 3) for q in Q[R(p)[0]]} for n, p in NM.items()})
if os.path.exists(PR + 'whole_gw_e30d64_s0_k305.json'): C = json.load(open(PR + 'whole_gw_e30d64_s0_k305.json'))['W']; print('exact sum (all sites) GW:', [round(sum(C[r + '|free']) / len(cl), 3) for r in R('gw')], ' decisions that differ from k = 32: %.3f' % (sum(sum(x != y for x, y in zip(C[r + '|free'], W[r + '|free'])) for r in R('gw')) / 3 / len(cl)))
P = {r: torch.load(f'{O}text2_{r}.pt', weights_only=False) for p in NM.values() for r in R(p)}; Z = P[R('g2')[0]]
for k in Z:
    if k == 'wino': continue
    im = Z[k]['img']; show(k + '  raw', {n: torch.stack([win(P[r][k]['true']) for r in R(p)]) for n, p in NM.items()}, im); show(k + '  right photo beats a wrong photo', {n: torch.stack([win(P[r][k]['true'][None] - P[r][k]['other']).mean(0) for r in R(p)]) for n, p in NM.items()}, im)
w = lambda x: ((x['s00'] - x['b0'] > x['s10'] - x['b1']) & (x['s11'] - x['b1'] > x['s01'] - x['b0'])).float(); show('Winoground text, photo-only', {n: torch.stack([w(P[r]['wino']) for r in R(p)]) for n, p in NM.items()}, torch.arange(len(Z['wino']['s00'])))
print()
for p in NM.values():
    for r in R(p):
        for f in (f'coco_{r}', f'coco_{p}_e30d64_s0', 'coco_g1_e30d64_s0'):
            if os.path.exists(f'{O}{f}.json') and r in (d := json.load(open(f'{O}{f}.json'))): print(r, 'alone', d[r]['alone']['rsum'], 'with CLIP', d[r]['fused']['rsum'], 'w', d[r]['w']); break
