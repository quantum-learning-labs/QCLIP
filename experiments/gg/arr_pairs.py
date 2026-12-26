"""A binding test made of real photos only (Visual Genome labels, photos of the ARO set, whose features are already on disk).  Description: 'a white cap and a black fence'.
  swap      photo A shows white cap + black fence, photo B shows black cap + white fence: the same four words fit both, so reading words one by one gives exactly 1/2 (Proposition 5)
  neither   the wrong photo has a cap and a fence of other colours, and something white and something black: every word fits, no pairing does
 Labels are used strictly: a noun counts only if it occurs once in the photo and carries one colour.
   arr_pairs.py make            items (CPU)                              -> out/gg/arr/pairs_items.json
   arr_pairs.py model           C256 seeds 0-2 (all structure, and words one by one) and CLIP B/32       -> out/gg/arr/pairs_model.json
   arr_pairs.py blip            BLIP fine-tuned on COCO, as a reference reader                            -> out/gg/arr/pairs_blip.json"""
import collections, io, itertools, json, math, os, pickle, random, sys, time, zipfile
MODE = sys.argv[1]; here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); OUT = 'out/gg/arr/'; t0 = time.time(); say = lambda *x: print(*x, f'[{time.time() - t0:.0f}s]', flush=True); D = '/cs/research/pplv/comp_bridge/qclip/data/'; ZIP = D + 'aro/raw/images.zip'
COL = dict(red='red', blue='blue', green='green', yellow='yellow', orange='orange', purple='purple', pink='pink', brown='brown', black='black', white='white', gray='gray', grey='gray', silver='silver', gold='gold', golden='gold', tan='tan')
if MODE == 'make':
    import torch, structure as ST; st = pickle.load(open('out/gg/struct.pkl', 'rb')); cn, cm = collections.Counter(), collections.Counter(); [(cn.update(s['nouns']), cm.update(w for m in s['mods'] for w in m)) for ss in st['train'] for s in ss]; nouns = {w for w, k in cn.most_common(2500) if k >= 20}; ST.set_lemmas(json.load(open('out/gg/lemmas.json'))); print('colour words in training captions', {c: cm[c] for c in sorted(set(COL.values()))})
    have = {int(k) for k in torch.load(D + 'react/img_aro.pt', weights_only=False)}; names = {int(x.split('/')[-1][:-4]): x for x in zipfile.ZipFile(ZIP).namelist() if x.lower().endswith('.jpg') and '__MACOSX' not in x}; ok = have & set(names); say('photos with features and pixels', len(ok))
    one, cols = {}, {}
    for a in json.load(open(D + 'vg/raw/attributes.json')):
        i = a['image_id']
        if i not in ok: continue
        nc, cnt, cc = collections.defaultdict(set), collections.Counter(), collections.Counter()
        for o in a['attributes']:
            n = o['names'][0].lower().strip() if o.get('names') else ''
            c = {COL[x.lower().strip()] for x in (o.get('attributes') or []) if x and x.lower().strip() in COL}; cc.update(c); n = ST.lem(n, 'n')
            if n in nouns and ' ' not in n: cnt[n] += 1; nc[n] |= c
        one[i] = {n: next(iter(c)) for n, c in nc.items() if len(c) == 1 and cnt[n] == 1 and cm[next(iter(c))] >= 20}; cols[i] = cc
    tab = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, nc in one.items():
        for n1, n2 in itertools.combinations(sorted(nc), 2):
            if nc[n1] != nc[n2]: tab[n1, n2][nc[n1], nc[n2]].append(i)
    rng = random.Random(0); swap, near = [], []
    for (n1, n2), t in tab.items():
        for (c1, c2), v in t.items():
            if c1 < c2 and (c2, c1) in t: swap += [dict(g=f'{n1} {n2} {c1} {c2}', n=[n1, n2], c=[c1, c2], a=a, b=b) for a, b in itertools.product(rng.sample(v, min(3, len(v))), rng.sample(t[c2, c1], min(3, len(t[c2, c1]))))]
            for a in v[:3]:
                w = [i for (d1, d2), u in t.items() if d1 not in (c1, c2) and d2 not in (c1, c2) for i in u if cols[i][c1] and cols[i][c2]]
                if w: near.append(dict(g=f'{n1} {n2} {c1} {c2} {a}', n=[n1, n2], c=[c1, c2], a=a, b=rng.choice(w)))
    rng.shuffle(near); json.dump(dict(swap=swap, near=near[:3000], names={str(i): names[i] for i in {x[k] for x in swap + near[:3000] for k in 'ab'}}), open(OUT + 'pairs_items.json', 'w')); say('swap items', len(swap), 'description pairs', len({x['g'] for x in swap}), '| neither items', len(near)); [print('  ', x) for x in rng.sample(swap, 5)]; sys.exit()
import torch, torch.nn.functional as F; I = json.load(open(OUT + 'pairs_items.json')); dev = 'cuda'; torch.set_grad_enabled(False)
photos = sorted({x[k] for q in ('swap', 'near') for x in I[q] for k in 'ab'}); row = {i: k for k, i in enumerate(photos)}; caps, at = [], {}
def cap(n, c):
    k = (*n, *c)
    if k not in at: at[k] = len(caps); caps.append(k)
    return at[k]
sw = torch.tensor([[row[x['a']], row[x['b']], cap(x['n'], x['c']), cap(x['n'], x['c'][::-1])] for x in I['swap']]); nr = torch.tensor([[row[x['a']], row[x['b']], cap(x['n'], x['c'])] for x in I['near']]); text = [f'a {c1} {n1} and a {c2} {n2}' for n1, n2, c1, c2 in caps]; say('photos', len(photos), 'captions', len(caps), 'swap', len(sw), 'neither', len(nr))
gs = sorted({x['g'] for x in I['swap']}); gi = torch.tensor([gs.index(x['g']) for x in I['swap']])
def ci95(v, grp=None, n=2000):
    """mean over groups (description pairs) with a bootstrap over groups"""
    if grp is not None: k = int(grp.max()) + 1; v = torch.zeros(k).index_add_(0, grp, v) / torch.bincount(grp, minlength=k)
    b = v[torch.randint(len(v), (n, len(v)), generator=torch.Generator().manual_seed(0))].mean(1); return [v.mean().item(), b.quantile(.025).item(), b.quantile(.975).item()]
win = lambda a, b: (a > b).float() + .5 * (a == b).float(); f3 = lambda t: '%.3f [%.3f, %.3f]' % tuple(t)
def report(name, P):
    """P [photos, captions].  both ways: evidence for the right two matches minus the wrong two (free of any preference for a photo or a caption)"""
    P = P.cpu().float(); a, b, x, y = sw.T; s = {'both ways': win(P[a, x] + P[b, y], P[a, y] + P[b, x]), 'photo for caption': (win(P[a, x], P[b, x]) + win(P[b, y], P[a, y])) / 2, 'caption for photo': (win(P[a, x], P[a, y]) + win(P[b, y], P[b, x])) / 2}; o = {k: ci95(v, gi) for k, v in s.items()}; a, b, x = nr.T; w = win(P[a, x], P[b, x]); o['neither: right photo first'] = ci95(w); say(f'{name:30s} swap: ' + '  '.join(f'{k} {f3(o[k])}' for k in s) + f'  | neither: {f3(o["neither: right photo first"])}'); return o, s['both ways'], w
R = {}
if MODE == 'model':
    src = open(os.path.join(here, 'arr_score.py')).read(); mean = {k: [0., 0.] for k in ('C256 full', 'C256 words one by one')}
    for seed in (0, 1, 2):
        E = {'__name__': 'score', '__file__': os.path.join(here, 'arr_score.py')}; sys.argv = ['arr_score.py', str(seed)]; exec(compile(src[:src.index('n, md, _, tok, _ = data.enc')], 'score_prefix', 'exec'), E); X, G, data, rd = E['X'], E['G'], E['data'], E['rd']; aro = X.Bo.imgmap('img_aro.pt'); rows = torch.tensor([aro[i] for i in photos]); S, Sb = data.S['test']['c256'], data.S['bank']['c256']
        C = G.encode_all([dict(nouns=[a, b], mods=[[c], [d]], frames=[]) for a, b, c, d in caps], data.V); assert (C[0][:, :2] > 0).all() and (C[1][:, :2, 0] > 0).all(), 'unknown word'
        L = X.cross(rd, S, rows, C) - X.Bo.lme(X.cross(rd, Sb, torch.arange(1000), C))[None]; T, Tb = E['tables'](S, rows), E['tables'](Sb, torch.arange(1000)); one = lambda T: sum(T[h][:, c.to(X.dev)] for h, c in ((0, C[0][:, 0]), (0, C[0][:, 1]), (1, C[1][:, 0, 0]), (1, C[1][:, 1, 0]))); W = one(T) - X.Bo.lme(one(Tb))[None]
        for name, P in (('C256 full', L), ('C256 words one by one', W)): R[f'{name} s{seed}'], u, w = report(f'{name} s{seed}', P); mean[name][0] = mean[name][0] + u / 3; mean[name][1] = mean[name][1] + w / 3
    for name, (u, w) in mean.items(): R[name] = {'both ways': ci95(u, gi), 'neither': ci95(w)}; say(f'== {name}, mean of 3 seeds: swap both ways {f3(R[name]["both ways"])}   neither {f3(R[name]["neither"])}')
    d = mean['C256 full'][1] - mean['C256 words one by one'][1]; R['full - one by one, neither'] = ci95(d); say('== structure against one by one on the look-alikes: %+.3f [%+.3f, %+.3f]' % tuple(R['full - one by one, neither']))
    g = data.glob['test'][rows].float().to(X.dev); R['CLIP B/32'], *_ = report('CLIP B/32', 100 * F.normalize(g, dim=-1) @ X.Bo.clip_text(text).t())
else:
    import multiprocessing as mp; from arr_blip import load_photo; from transformers import BlipForImageTextRetrieval, AutoTokenizer
def blip():
    hub = '/cs/research/pplv/comp_bridge/qclip_wt/.hf/hub/models--Salesforce--blip-itm-base-coco/snapshots/'; path = hub + os.listdir(hub)[0]; m = BlipForImageTextRetrieval.from_pretrained(path).to(dev).half().eval(); tk = AutoTokenizer.from_pretrained(path); V = torch.empty(len(photos), 577, 768, dtype=torch.half, device=dev)
    with mp.get_context('spawn').Pool(7) as pool:
        buf, k = [], 0
        for x in pool.imap(load_photo, [(ZIP, I['names'][str(i)]) for i in photos], chunksize=16):
            buf.append(torch.from_numpy(x))
            if len(buf) == 64 or k + len(buf) == len(photos): V[k:k + len(buf)] = m.vision_model(pixel_values=torch.stack(buf).to(dev)).last_hidden_state; k += len(buf); buf = []
    say('photos encoded', k); e = tk(text, padding=True, return_tensors='pt'); ids, am = e.input_ids.to(dev), e.attention_mask.to(dev); need = torch.unique(torch.cat([sw[:, [0, 2]], sw[:, [0, 3]], sw[:, [1, 2]], sw[:, [1, 3]], nr[:, [0, 2]], nr[:, [1, 2]]]), dim=0); P = torch.zeros(len(photos), len(caps))
    for r in need.split(512): p, c = r[:, 0].to(dev), r[:, 1].to(dev); h = m.text_encoder(input_ids=ids[c], attention_mask=am[c], encoder_hidden_states=V[p], encoder_attention_mask=torch.ones(len(r), 577, dtype=torch.long, device=dev), return_dict=True).last_hidden_state[:, 0]; z = m.itm_head(h).float(); P[r[:, 0], r[:, 1]] = (z[:, 1] - z[:, 0]).cpu()
    R['BLIP'], *_ = report('BLIP (COCO)', P)
if __name__ == '__main__':
    if MODE == 'blip': blip()
    json.dump(R, open(f'{OUT}pairs_{MODE}.json', 'w'), indent=1); print('PAIRS DONE')
