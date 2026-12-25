"""Items of the SAM coverage test (CPU).  test = the 1,044 word-free relations of whole.py; dev = the same construction on the other half of the photos, no shared COCO id.  -> items.pt, coco_ids.txt"""
import sys, json, pickle, collections, random, torch
sys.path.insert(0, 'experiments/gg'); import gg as G
D = 'data/'; O = sys.argv[1]; st = pickle.load(open(G.ST, 'rb')); cn, ct = collections.Counter(), collections.Counter()
for ss in st['train']:
    for s in ss: cn.update(s['nouns']); ct.update(t for _, p, _ in s['frames'] for t in p.split())
V = {'n': G.Vocab(cn, 3000), 't': G.Vocab(ct, 2000)}; LM = json.load(open('out/gg/lemmas.json')); art = lambda p: ' '.join(w for w in p.split() if w not in ('the', 'a', 'an'))
SYM = {'near', 'next to', 'beside', 'with', 'and', 'by', 'touching', 'close to', 'around', 'along', 'at', 'of', 'against', 'besides', 'alongside', 'in', 'have', 'has', 'are', 'is', 'together', 'talking to', 'facing'}
P = torch.load('out/gg/probe/data.pt', weights_only=False); g = P['G']; rel = [(a, b, art(p), s, o, i) for a, b, p, s, o, i in P['rel']]; PV = {w for w, _ in collections.Counter(r[2] for r in rel).most_common(600)}
im = sorted({r[5] for r in rel}); random.Random(0).shuffle(im); half = set(im[:len(im) // 2]), set(im[len(im) // 2:])
N = lambda w: w if V['n'](w) else LM['n'].get(w.split()[-1], w.split()[-1]) if w.split() else w; T = lambda p: ' '.join(w if V['t'](w) else LM['p'].get(w, w) for w in p.split())
meta = {int(r['image_id']): int(r['coco_id']) for r in json.load(open(D + 'vg/raw/image_data.json')) if r.get('coco_id')}; imtr = {int(k): int(v) for k, v in torch.load(D + 'react/img_coco_train2017.pt', weights_only=False).items()}
cnt = collections.Counter((r[2], r[3], r[4]) for r in rel)
def items(ho):
    grp = collections.defaultdict(lambda: ([], [])); te = []
    for r in rel:
        if r[5] in ho and r[3] != r[4] and r[2] in PV and r[2] not in SYM: k = tuple(sorted(r[3:5])); grp[(r[2], *k)][int(r[3] != k[0])].append(r)
    for h2 in grp.values(): n = min(map(len, h2)); te += [r for h in h2 for r in random.Random(1).sample(h, n)]
    return [r for r in te if V['n'](N(r[3])) and V['n'](N(r[4])) and N(r[3]) != N(r[4]) and any(V['t'](w) for w in T(r[2]).split())]
Gr = torch.load(D + 'react/graphs_train.pt', map_location='cpu', weights_only=False); so, sc, bx = Gr['obj_start'], Gr['obj_score'], Gr['obj_box']; wh = torch.load('out/gg/grid/size_train.pt').float()
def pack(ok):
    coco = torch.tensor([meta[r[5]] for r in ok]); u, inv = torch.unique(coco, return_inverse=True); B = torch.zeros(len(u), G.NOBJ, 4); M = torch.zeros(len(u), G.NOBJ, dtype=torch.bool)
    for k, c in enumerate(u.tolist()):
        q = imtr[c]; a, b = int(so[q]), int(so[q + 1])
        if b > a: o = torch.argsort(sc[a:b], descending=True)[:G.NOBJ]; B[k, :len(o)] = (bx[a:b][o] / wh[q].repeat(2)).clamp(0, 1); M[k, :len(o)] = True
    tb = lambda j: (lambda q: torch.cat([q[:, :2] - q[:, 2:4] / 2, q[:, :2] + q[:, 2:4] / 2], 1))(g[torch.tensor([r[j] for r in ok])])
    rk = torch.tensor([min(x) / max(x) >= .3 and r[2] != 'on' for r in ok for x in [(cnt[(r[2], r[3], r[4])], cnt[(r[2], r[4], r[3])])]])
    return dict(coco=u, wh=wh[torch.tensor([imtr[c] for c in u.tolist()])], inv=inv, tb=torch.stack([tb(0), tb(1)], 1).float(), names=[(N(r[3]), r[2], N(r[4])) for r in ok], det=B, dmask=M, reliable=rk, cl=torch.tensor([r[5] for r in ok]))
test = pack(items(half[0])); tc = set(test['coco'].tolist()); dv = [r for r in items(half[1]) if meta.get(r[5]) in imtr and meta[r[5]] not in tc]; ph = sorted({meta[r[5]] for r in dv}); random.Random(7).shuffle(ph); keep = set(ph[:700]); dev = pack([r for r in dv if meta[r[5]] in keep])
def iou(t, b): lo, hi = torch.maximum(t[:, None, :2], b[..., :2]), torch.minimum(t[:, None, 2:], b[..., 2:]); q = (hi - lo).clamp(min=0).prod(-1); ar = lambda z: (z[..., 2:] - z[..., :2]).clamp(min=0).prod(-1); return q / (ar(t)[:, None] + ar(b) - q).clamp(min=1e-9)
W = G.windows(); print('dev photos available', len(ph))
for n, d in (('test', test), ('dev', dev)):
    out = []
    for w in (0, 1):
        b, m = d['det'][d['inv']], d['dmask'][d['inv']]
        if w: b = torch.cat([b, W.expand(len(b), -1, -1)], 1); m = torch.cat([m, m.new_ones(len(m), len(W))], 1)
        (va, ja), (vb, jb) = [(iou(d['tb'][:, j], b) * m).max(1) for j in (0, 1)]; out += [f"{torch.stack([va, vb]).ge(.5).float().mean():.3f} / {((va >= .5) & (vb >= .5) & (ja != jb)).float().mean():.3f}"]
    print(n, 'items', len(d['inv']), 'photos', len(d['coco']), 'reliable', int(d['reliable'].sum()), '| one / both: detector', out[0], ' + windows', out[1], flush=True)
torch.save(dict(test=test, dev=dev, windows=W), O + '/items.pt'); open(O + '/coco_ids.txt', 'w').write('\n'.join(f'{c:012d}.jpg' for c in test['coco'].tolist() + dev['coco'].tolist()) + '\n'); print('EXPORT DONE')
