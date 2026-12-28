"""Declared subsets, from labels only -> out/gg/vgx/aux.json {test: {flag: [bool per item]}}, and the label-only shortcut 'dominant colour goes with the usually bigger noun'."""
import collections, json, math, re, sys, zipfile, numpy as np; sys.path.insert(0, 'experiments/gg'); import structure as ST
O = 'out/gg/vgx/'; D = '/cs/research/pplv/comp_bridge/qclip/data/vg/raw/'; I = json.load(open(O + 'items.json')); ST.set_lemmas(json.load(open('out/gg/lemmas.json'))); lem = lambda w: ST.lem(w, 'n'); need = set(I['photos']); wh = {m['image_id']: m['width'] * m['height'] for m in json.load(open(D + 'image_data.json'))}
COL = dict(red='red', blue='blue', green='green', yellow='yellow', orange='orange', purple='purple', pink='pink', brown='brown', black='black', white='white', gray='gray', grey='gray', silver='silver', gold='gold', golden='gold', tan='tan'); SYN = [set(s.split()) for s in ('shirt top sweater jersey blouse tee', 'letter sign writing word number text logo', 'line stripe', 'coat jacket', 'cap hat helmet', 'pant jean trouser short', 'shoe sneaker boot', 'bag backpack purse', 'pole post', 'car vehicle', 'couch sofa', 'cup mug', 'road street', 'plate dish', 'rock stone', 'building house')]; BAD = {'cool', 'frost', 'pacifi', 'clothe'}
size, dom, count = collections.defaultdict(list), {}, collections.defaultdict(collections.Counter)
for a in json.load(open(D + 'attributes.json')):
    i = a['image_id']; ar = collections.Counter()
    for o in a['attributes']:
        n = lem(o['names'][0].lower().strip() if o.get('names') else ''); s = o['w'] * o['h'] / max(wh[i], 1)
        if i in need:
            count[i][n] += 1
            for c in {COL[x.lower().strip()] for x in (o.get('attributes') or []) if x and x.lower().strip() in COL}: ar[c] += s
        else: size[n].append(s)
    if i in need: dom[i] = ar
med = {n: float(np.median(v)) for n, v in size.items() if len(v) >= 10}; said = collections.defaultdict(set)
for a in json.loads(zipfile.ZipFile(D + 'region_descriptions.json.zip').read('region_descriptions.json')):
    i = a.get('id', a.get('image_id'))
    for r in a['regions']:
        if r['image_id'] in need:
            w = re.findall(r'[a-z]+', r['phrase'].lower())
            for k, x in enumerate(w):
                if x in COL:
                    if k + 1 < len(w): said[r['image_id']].add((lem(w[k + 1]), COL[x]))
                    if k > 1 and w[k - 1] in ('is', 'are'): said[r['image_id']].add((lem(w[k - 2]), COL[x]))
def iou(p, q): w, h = min(p[0] + p[2], q[0] + q[2]) - max(p[0], q[0]), min(p[1] + p[3], q[1] + q[3]) - max(p[1], q[1]); s = max(w, 0) * max(h, 0); return s / max(p[2] * p[3] + q[2] * q[3] - s, 1)
A = {}; q = I['colour']; ratio = [abs(math.log(max(med.get(x['n'][0], 0), 1e-9) / max(med.get(x['n'][1], 0), 1e-9))) if all(n in med for n in x['n']) else 99 for x in q]
con = [any((n, c) in said[p] for p, cs in ((x['a'], x['c'][::-1]), (x['b'], x['c'])) for n, c in zip(x['n'], cs)) for x in q]; syn = [any(set(x['n']) <= s for s in SYN) or bool(set(x['n']) & BAD) for x in q]; ov = [max(iou(*x['ba']), iou(*x['bb'])) >= .5 for x in q]
A['colour'] = {'nouns of similar usual size': [r < math.log(3) for r in ratio], 'nouns of different usual size': [math.log(3) <= r < 50 for r in ratio], 'clean labels': [not (a or b or c) for a, b, c in zip(con, syn, ov)]}; A['colour']['clean labels, similar size'] = [a and b for a, b in zip(A['colour']['clean labels'], A['colour']['nouns of similar usual size'])]
q2 = I['direction']; A['direction'] = {'one labelled object per noun': [all(count[p][n] == 1 for p in (x['a'], x['b']) for n in x['n']) for x in q2]}
d = lambda i, c: math.log((dom[i][c[0]] + 1e-6) / (dom[i][c[1]] + 1e-6)); sc = np.array([np.sign((d(x['a'], x['c']) - d(x['b'], x['c'])) * math.log(med[x['n'][0]] / med[x['n'][1]])) if r < 50 else 0 for x, r in zip(q, ratio)]); A['shortcut'] = (sc / 2 + .5).tolist()
json.dump(A, open(O + 'aux.json', 'w')); print({t: {k: sum(v) for k, v in A[t].items()} for t in ('colour', 'direction')}, 'contradicted', sum(con), 'synonyms', sum(syn), 'overlap', sum(ov)); s = np.array(A['colour']['nouns of similar usual size']); print('label-only shortcut (items) %.3f, similar size %.3f, different %.3f' % ((sc / 2 + .5).mean(), (sc / 2 + .5)[s].mean(), (sc / 2 + .5)[~s].mean()), 'AUX DONE')
