"""Natural colour pairs: is the weak evidence for the right pairing (.25 bits) a POINTING problem (noun read on the wrong region) or a READING problem (colour read badly on the right region)?  Diagnosis only: Visual Genome boxes are used to look, never to score a model.
   arr_point.py <seeds>   -> out/gg/arr/point.json"""
import collections, json, math, os, sys, time, torch, torch.nn.functional as F
seeds = [int(x) for x in sys.argv[1].split(',')]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); OUT = 'out/gg/arr/'; D = '/cs/research/pplv/comp_bridge/qclip/data/'; t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); two = math.log(2); sc = open(os.path.join(here, 'arr_score.py')).read(); import structure as ST; ST.set_lemmas(json.load(open('out/gg/lemmas.json')))
COL = dict(red='red', blue='blue', green='green', yellow='yellow', orange='orange', purple='purple', pink='pink', brown='brown', black='black', white='white', gray='gray', grey='gray', silver='silver', gold='gold', golden='gold', tan='tan')
I = json.load(open(OUT + 'pairs_items.json'))['swap']; photos = sorted({x[k] for x in I for k in 'ab'}); row = {i: k for k, i in enumerate(photos)}; ps = set(photos); size = {m['image_id']: (m['width'], m['height']) for m in json.load(open(D + 'vg/raw/image_data.json')) if m['image_id'] in ps}; obj = {}
for a in json.load(open(D + 'vg/raw/attributes.json')):
    if a['image_id'] not in ps: continue
    w, h = size[a['image_id']]
    for o in a['attributes']:
        n = ST.lem(o['names'][0].lower().strip(), 'n') if o.get('names') else ''; c = {COL[x.lower().strip()] for x in (o.get('attributes') or []) if x and x.lower().strip() in COL}
        if len(c) == 1: obj[a['image_id'], n, next(iter(c))] = [o['x'] / w, o['y'] / h, (o['x'] + o['w']) / w, (o['y'] + o['h']) / h]
# one line per labelled object: photo, noun, its true colour, the other colour of the pair
key, L = {}, []
def add(p, n, c, d):
    k = (p, n, c, d)
    if k not in key: key[k] = len(L); L.append((row[p], n, c, d, obj[p, n, c]))
    return key[k]
Q = torch.tensor([[add(x['a'], x['n'][0], x['c'][0], x['c'][1]), add(x['a'], x['n'][1], x['c'][1], x['c'][0]), add(x['b'], x['n'][0], x['c'][1], x['c'][0]), add(x['b'], x['n'][1], x['c'][0], x['c'][1])] for x in I]); GI = torch.unique(torch.tensor([hash(x['g']) % (1 << 40) for x in I]), return_inverse=True)[1]; box = torch.tensor([l[4] for l in L]).clamp(0, 1); pr = torch.tensor([l[0] for l in L]); cols = sorted(set(COL.values())); true = torch.tensor([cols.index(l[2]) for l in L]); say('objects', len(L), 'pairs', len(I), 'most common colour', '%.2f' % (torch.bincount(true).max().item() / len(L)))
def boot(v, g, n=2000): _, g = torch.unique(g, return_inverse=True); v = torch.zeros(int(g.max()) + 1).index_add_(0, g, v.float()) / torch.bincount(g); z = v[torch.randint(len(v), (n, len(v)), generator=torch.Generator().manual_seed(0))].mean(1); return [v.mean().item(), z.quantile(.025).item(), z.quantile(.975).item()]
A = collections.defaultdict(list)
for seed in seeds:
    E = {'__name__': 'score', '__file__': os.path.join(here, 'arr_score.py')}; sys.argv = ['arr_score.py', str(seed)]; exec(compile(sc[:sc.index('n, md, _, tok, _ = data.enc')], 'score_prefix', 'exec'), E); X, G, data, rd, dev = E['X'], E['G'], E['data'], E['rd'], E['dev']; aro = X.Bo.imgmap('img_aro.pt'); rows = torch.tensor([aro[i] for i in photos]); S = data.S['test']['c256']; C = G.encode_all([dict(nouns=[l[1]], mods=[[l[2]]], frames=[]) for l in L], data.V); noun = C[0][:, 0]; cid = G.encode_all([dict(nouns=['car'], mods=[[c]], frames=[]) for c in cols], data.V)[1][:, 0, 0]; known = cid > 0; assert (noun > 0).all()
    sb, sm = S['box'][rows][pr], S['mask'][rows][pr]; lo, hi = torch.maximum(box[:, None, :2], sb[..., :2]), torch.minimum(box[:, None, 2:], sb[..., 2:]); q = (hi - lo).clamp(min=0).prod(-1); ar = lambda z: (z[..., 2:] - z[..., :2]).clamp(min=0).prod(-1); iou = torch.where(sm, q / (ar(box)[:, None] + ar(sb) - q).clamp(min=1e-9), torch.zeros(())); best, right = iou.max(1); right = right + 2
    top, mass, rd_, whole = [], [], [], []
    for r in torch.arange(len(L)).split(200):
        T = rd.state(S, rows[pr[r]]); lp = T['logpi'].masked_fill(~T['valid'], X.NEG); j = torch.arange(len(r), device=dev); N = lp + T['n'][j, :, noun[r].to(dev)]; po = N.softmax(1); top.append(N.argmax(1).cpu()); mass.append(po[j, right[r].to(dev)].cpu()); rd_.append((T['m'][:, :, cid.clamp(min=0).to(dev)] / two).cpu())      # log2 p(colour | region) [objects, regions, colours]
    top, mass, M = torch.cat(top), torch.cat(mass), torch.cat(rd_); p0 = (rd.lp0['m'][cid.clamp(min=0).to(dev)] / two).cpu(); ix = torch.arange(len(L)); bad = ~known; pick = lambda s, rel: (M[ix, s] - (p0 if rel else 0)).masked_fill(bad, -1e9).argmax(-1) == true
    f = F.normalize(S['feat32'][rows][pr].float(), dim=-1); t = X.Bo.clip_text([f'a {c} {l[1]}' for l in L for c in cols]).cpu().view(len(L), len(cols), -1); clip_right = torch.einsum('nd,ncd->nc', f[ix, (right - 2).clamp(min=0)], t).argmax(-1) == true
    A['iou'].append(best); A['top'].append(top); A['right'].append(right); A['mass'].append(mass)
    for n, s in (('own region', top), ('right box', right), ('whole photo', torch.ones_like(top))): A[f'colour, {n}, raw'].append(pick(s, False)); A[f'colour, {n}, relative'].append(pick(s, True)); d = torch.tensor([cols.index(l[3]) for l in L]); A[f'contrast, {n}'].append(M[ix, s, true] - M[ix, s, d])       # log2 p(true colour | region) / p(other colour | region)
    A['clip'].append(clip_right); say('seed', seed)
A = {k: torch.stack(v) for k, v in A.items()}; R = {}; m_ = lambda v: v.float().mean().item(); bx = A['iou'][0] >= .5; print(f'\nobjects with a box (overlap >= .5): {m_(bx):.2f}   (>= .3: {m_(A["iou"][0] >= .3):.2f})'); ok = (A['top'] == A['right']); print(f'noun read on the right box, when there is one: {m_(ok[:, bx]):.2f}; on another box {m_(((A["top"] >= 2) & ~ok)[:, bx]):.2f}; on the whole photo or nothing {m_((A["top"] < 2)[:, bx]):.2f};  probability on the right box {m_(A["mass"][:, bx]):.2f}')
R['boxed'] = m_(bx); R['pointed right'] = m_(ok[:, bx]); R['mass on right box'] = m_(A['mass'][:, bx])
print('\ncolour named right among', len(cols), 'colours (objects with a box)')
for n in ('own region', 'right box', 'whole photo'): R[f'colour {n}'] = [m_(A[f'colour, {n}, raw'][:, bx]), m_(A[f'colour, {n}, relative'][:, bx])]; print(f'   read on {n:12s} most probable {R[f"colour {n}"][0]:.2f}   most above its default {R[f"colour {n}"][1]:.2f}   evidence for the true colour against the other one of the pair {A[f"contrast, {n}"][:, bx].mean():.2f} bits')
R['colour CLIP crop'] = m_(A['clip'][0][bx]); print(f'   CLIP B/32 on the right crop, "a <colour> <noun>": {R["colour CLIP crop"]:.2f}')
print('\nevidence for the right pairing with hard regions, pairs where all four objects have a box'); four = bx[Q].all(1); g = GI[four]; print('   pairs', int(four.sum()), 'descriptions', len(torch.unique(g)))
for n in ('own region', 'right box'): c = A[f'contrast, {n}'][:, Q].sum(-1) / 2; o = c[:, four]; w = ((o > 0).float() + .5 * (o == 0).float()).mean(0); R[f'pairs {n}'] = dict(bits=o.mean().item(), both=boot(w, g)); print(f'   {n:12s} {o.mean():.2f} bits, both ways %.3f [%.3f, %.3f]' % tuple(R[f'pairs {n}']['both']))
json.dump(R, open(OUT + 'point.json', 'w'), indent=1); torch.save(four, OUT + 'point_four.pt'); print('POINT DONE')
