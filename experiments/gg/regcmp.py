"""Paired comparison of A (captions), B (+ region text on the whole image), C (+ region text on the reduced scene): seed means, image-clustered bootstrap of the differences.  CPU, seconds."""
import json, torch, sys
O = 'out/gg/board/'; A, B, C = (['%s_e30d64_s%d' % (p, s) for s in (0, 1)] for p in ('gg', 'rw', 'rr')); win = lambda d: (d > 0).float() + .5 * (d == 0).float()
def boot(x, cl, n=4000):
    u, inv = torch.unique(cl, return_inverse=True); s = torch.zeros(len(u)).index_add_(0, inv, x); c = torch.zeros(len(u)).index_add_(0, inv, torch.ones(len(x))); g = torch.Generator().manual_seed(0)
    b = torch.cat([(lambda r: s[r].sum(1) / c[r].sum(1))(torch.randint(len(u), (200, len(u)), generator=g)) for _ in range(n // 200)]); return '%+.3f [%+.3f, %+.3f]' % (x.mean(), b.quantile(.025), b.quantile(.975))
def show(name, f, cl):
    a, b, c = (torch.stack([f(r) for r in R]) for R in (A, B, C)); q = lambda t: '%.3f (%s)' % (t.mean(), ' '.join('%.3f' % v for v in t.mean(1)))
    print(f'{name:34s} n={len(cl):5d}  A {q(a)}  B {q(b)}  C {q(c)} | B-A {boot(b.mean(0) - a.mean(0), cl)} | C-B {boot(c.mean(0) - b.mean(0), cl)}')
W = json.load(open('out/gg/probe/balanced_items_gg_e30d64_s0.json')); show('PRIMARY direction, words = .5', lambda r: torch.tensor(W[r]), torch.tensor(W['img']))
P = {r: torch.load(f'{O}text2_{r}.pt', weights_only=False) for r in A + B + C}; pr = {k: torch.stack([torch.load(f'{O}text2_blind_e30_s{s}.pt', weights_only=False)[k]['true'] for s in range(4)]).mean(0) for k in P[A[0]] if k != 'wino'}
for k in pr:
    im = P[A[0]][k]['img']; show(k + ' photo-only', lambda r: win(P[r][k]['true'] - P[r][k]['prior']), im); m = pr[k] < 0
    if k in ('aro_rel', 'aro_att', 'svo_swap_full'): show(k + ' photo-only, words mislead', lambda r: win(P[r][k]['true'] - P[r][k]['prior'])[m], im[m])
def wt(r): x = P[r]['wino']; return ((x['s00'] - x['b0'] > x['s10'] - x['b1']) & (x['s11'] - x['b1'] > x['s01'] - x['b0'])).float()
def wi(r): x = P[r]['wino']; return ((x['s00'] > x['s01']) & (x['s11'] > x['s10'])).float()
ids = torch.arange(len(wt(A[0]))); show('winoground text (photo-only)', wt, ids); show('winoground image', wi, ids)
for f in ('coco_gg_e30d64_s0', 'coco_rw_e30d64_s0'):
    try: d = json.load(open(O + f + '.json'))
    except FileNotFoundError: continue
    print({k: (v.get('alone', v).get('rsum'), v.get('fused', {}).get('rsum')) for k, v in d.items()})
