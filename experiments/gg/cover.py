"""CPU.  1) paired intervals for whole.py; 2) how many word-free items have both objects covered by different sites (IoU >= .5) under each site set: detector top 12 | all detections | detector-free multi-scale windows"""
import json, torch, random, collections, pickle, math, itertools
d = json.load(open('out/gg/probe/whole_gg_e30d64_s0.json')); W = {k: torch.tensor(v) for k, v in d['W'].items()}; cl = torch.tensor(d['img']); cov = torch.tensor(d['cov'])
def boot(x, m, n=4000):
    u, inv = torch.unique(cl[m], return_inverse=True); x = x[m]; s = torch.zeros(len(u)).index_add_(0, inv, x); c = torch.zeros(len(u)).index_add_(0, inv, torch.ones(len(x))); q = torch.randint(len(u), (n, len(u)), generator=torch.Generator().manual_seed(0)); b = s[q].sum(1) / c[q].sum(1); return '%+.3f [%+.3f, %+.3f]' % (x.mean(), b.quantile(.025), b.quantile(.975))
A = lambda p, k: torch.stack([W[f'{p}_e30d64_s{s}|{k}'] for s in range(3)]).mean(0); al = torch.ones(len(cl), dtype=torch.bool)
for nm, m in (('all', al), ('both detected', cov), ('not both detected', ~cov)):
    print(nm, int(m.sum()), 'CLIP', boot(W['clip|free'], m)); [print('   %-7s' % k, ' | '.join(f'{n} {boot(v, m)}' for n, v in (('A', A('gg', k)), ('B', A('rw', k)), ('G1', A('g1', k)), ('G2', A('g2', k)), ('G2-B', A('g2', k) - A('rw', k)), ('G1-A', A('g1', k) - A('gg', k)), ('G2-A', A('g2', k) - A('gg', k))))) for k in ('free', 'forced', 'true')]
print('   G2 forced - free, both detected', boot(A('g2', 'forced') - A('g2', 'free'), cov), ' G2 minus chance, free', boot(A('g2', 'free') - .5, al))
P = torch.load('out/gg/probe/data.pt', weights_only=False); g = P['G']; art = lambda p: ' '.join(w for w in p.split() if w not in ('the', 'a', 'an'))
SYM = {'near', 'next to', 'beside', 'with', 'and', 'by', 'touching', 'close to', 'around', 'along', 'at', 'of', 'against', 'besides', 'alongside', 'in', 'have', 'has', 'are', 'is', 'together', 'talking to', 'facing'}
rel = [(a, b, art(p), s, o, i) for a, b, p, s, o, i in P['rel']]; pc = collections.Counter(r[2] for r in rel); PV = {w for w, _ in pc.most_common(600)}; im = sorted({r[5] for r in rel}); random.Random(0).shuffle(im); ho = set(im[:len(im) // 2]); grp = collections.defaultdict(lambda: ([], []))
for r in rel:
    if r[5] in ho and r[3] != r[4] and r[2] in PV and r[2] not in SYM: k = tuple(sorted(r[3:5])); grp[(r[2], *k)][int(r[3] != k[0])].append(r)
te = []
for q in grp.values(): n = min(map(len, q)); te += [r for h in q for r in random.Random(1).sample(h, n)]
meta = {int(r['image_id']): int(r['coco_id']) for r in json.load(open('data/vg/raw/image_data.json')) if r.get('coco_id')}; imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; GR = torch.load('data/react/graphs_train.pt', weights_only=False, map_location='cpu'); wh = torch.load('out/gg/reg/imsize.pt', weights_only=False).float()
xy = lambda q: torch.cat([q[:2] - q[2:4] / 2, q[:2] + q[2:4] / 2]); T = [(xy(g[r[0]]), xy(g[r[1]]), imtr[meta[r[5]]]) for r in te]
def iou(t, b): lo, hi = torch.maximum(t[:2], b[:, :2]), torch.minimum(t[2:], b[:, 2:]); q = (hi - lo).clamp(min=0).prod(-1); return q / ((t[2:] - t[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(-1) - q).clamp(min=1e-9)
def windows(sc, ar, st=.5):
    o = []
    for s in sc:
        for a in ar:
            w, h = min(s * math.sqrt(a), 1), min(s / math.sqrt(a), 1); nx, ny = (max(1, math.ceil((1 - z) / (z * st) - 1e-9) + 1) for z in (w, h)); xs = [i * (1 - w) / max(nx - 1, 1) for i in range(nx)]; ys = [i * (1 - h) / max(ny - 1, 1) for i in range(ny)]; o += [(x, y, x + w, y + h) for x in xs for y in ys]
    return torch.tensor(sorted(set(o)))
def rep(n, f):
    b = c = 0; e = 0; near = []
    for ta, tb, r in T:
        B = f(r)
        if len(B) == 0: continue
        va, vb = iou(ta, B), iou(tb, B); (x, i), (y, j) = va.max(0), vb.max(0); b += float(x >= .5) + float(y >= .5); c += bool(x >= .5 and y >= .5 and i != j); e += bool(x >= .3 and y >= .3 and i != j); near += [x.item(), y.item()]
    print(f'{n:46s} object covered {b / 2 / len(T):.3f}   both, different sites {c / len(T):.3f}   at IoU .3 {e / len(T):.3f}   mean best IoU {sum(near) / len(near):.2f}', flush=True)
def det(r, k=None): a, z = int(GR['obj_start'][r]), int(GR['obj_start'][r + 1]); b = GR['obj_box'][a:z] / wh[r].repeat(2); return b if k is None else b[GR['obj_score'][a:z].argsort(descending=True)[:k]]
rep('detector top 12 (now)', lambda r: det(r, 12)); rep('all detections (mean %.1f)' % (len(GR['obj_box']) / (len(GR['obj_start']) - 1)), det)
for n, sc, ar in (('windows 1, 1/2, 1/4, square', (1, .5, .25), (1,)), ('windows 1..1/4, 3 shapes', (.71, .5, .35, .25), (.5, 1, 2)), ('windows .7,.4,.22, 3 shapes', (.7, .4, .22), (.4, 1, 2.5)), ('windows .7,.4,.22,.12, 3 shapes', (.7, .4, .22, .12), (.4, 1, 2.5))): B = windows(sc, ar); rep(f'{n} ({len(B)})', lambda r: B); rep(f'   + detector top 12', lambda r: torch.cat([det(r, 12), B]))
