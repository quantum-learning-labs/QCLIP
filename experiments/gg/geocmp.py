"""Position-only role register vs shared crop state (reports/2026-12-24_gg_geometry_roles.md).  Runs that exist are used, 3 seeds per arm; image-clustered bootstrap of the seed means.  CPU.
A gg captions | B rw + region text | G1 g1 captions, position roles | G2 g2 + region text, position roles | G3 g3 = G2 with parses v2"""
import json, torch, os, pickle, glob
O = 'out/gg/board/'; ARM = {k: [r for r in ('%s_e30d64_s%d' % (p, s) for s in range(3)) if os.path.exists(f'{O}text2_{r}.pt')] for k, p in (('A', 'gg'), ('B', 'rw'), ('G1', 'g1'), ('G2', 'g2'), ('G3', 'g3'))}; print({k: len(v) for k, v in ARM.items()})
win = lambda d: (d > 0).float() + .5 * (d == 0).float()
def boot(x, cl, n=4000):
    u, inv = torch.unique(cl, return_inverse=True); s = torch.zeros(len(u)).index_add_(0, inv, x); c = torch.zeros(len(u)).index_add_(0, inv, torch.ones(len(x))); g = torch.Generator().manual_seed(0)
    b = torch.cat([(lambda r: s[r].sum(1) / c[r].sum(1))(torch.randint(len(u), (200, len(u)), generator=g)) for _ in range(n // 200)]); return '%+.3f [%+.3f, %+.3f]' % (x.mean(), b.quantile(.025), b.quantile(.975))
def show(name, f, cl):
    t = {k: torch.stack([f(r) for r in R]) for k, R in ARM.items() if R}; print(f'\n{name}  n={len(cl)}  images={len(torch.unique(cl))}\n   ' + '  '.join('%s %.3f (%s)' % (k, v.mean(), ' '.join('%.3f' % x for x in v.mean(1))) for k, v in t.items()))
    print('   ' + ' | '.join(f'{a}-{b} {boot(t[a].mean(0) - t[b].mean(0), cl)}' for a, b in (('G2', 'B'), ('G1', 'A'), ('G3', 'G2'), ('B', 'A')) if a in t and b in t))
W = {}; IMG = None
for f in glob.glob('out/gg/probe/geo_items_*.json'):
    d = json.load(open(f)); im = d.pop('img'); assert IMG in (None, im); IMG = im; W.update(d)
show('REQUIRED 1  word-free direction, true boxes', lambda r: torch.tensor(W[r]).float(), torch.tensor(IMG))
P = {r: torch.load(f'{O}text2_{r}.pt', weights_only=False) for R in ARM.values() for r in R}; Z = P[ARM['A'][0]]; ph = lambda k, m=slice(None): (lambda r: win(P[r][k]['true'] - P[r][k]['prior'])[m]); raw = lambda k: (lambda r: win(P[r][k]['true']))
show('REQUIRED 2  SVO swap, photo-only', ph('svo_swap_full'), Z['svo_swap_full']['img']); show('SAME SIGN   SugarCrepe swap-object, photo-only', ph('sc_swap_object'), Z['sc_swap_object']['img'])
lr = torch.tensor(pickle.load(open('data/aro/processed/test_rel.pkl', 'rb'))['true_caption'].str.contains('to the left of|to the right of').values)
show('ARO-Rel left/right, photo-only', ph('aro_rel', lr), Z['aro_rel']['img'][lr]); show('ARO-Rel other, photo-only', ph('aro_rel', ~lr), Z['aro_rel']['img'][~lr])
for k in ('aro_att', 'sc_swap_atribute', 'sc_replace_relation', 'sc_replace_attribute', 'sc_replace_object'): show(k + ', photo-only', ph(k), Z[k]['img'])
for k in ('svo_swap_full', 'aro_rel', 'sc_swap_object', 'sc_replace_relation'): show(k + ', raw score (words + photo)', raw(k), Z[k]['img'])
def wt(r): x = P[r]['wino']; return ((x['s00'] - x['b0'] > x['s10'] - x['b1']) & (x['s11'] - x['b1'] > x['s01'] - x['b0'])).float()
show('Winoground text, photo-only (chance .25)', wt, torch.arange(len(Z['wino']['s00'])))
print(); [print(r, {k: (v.get('alone', v).get('rsum'), v.get('fused', {}).get('rsum')) for k, v in json.load(open(f'{O}coco_{r}.json')).items()}) for r in P if os.path.exists(f'{O}coco_{r}.json')]
