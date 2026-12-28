"""Natural pairs on photos no model of ours has seen: Visual Genome photos without a COCO id and outside the ARO set.  No written negatives.
 colour     photo A: 'a white cap and a black fence', photo B: 'a black cap and a white fence'.  A noun counts only if it is labelled once in the photo and carries one colour.
 direction  photo A: 'a house behind a tree', photo B: 'a tree behind a house' (in front of -> behind; above / over / on top of -> under).  A photo that shows both ways is not used.
 Per description at most 4 pairs, every photo once per description.  People and body parts are left out of the colour test.  'mix' marks colour pairs people do not separate reliably (not in the primary set).
 Labels are never compared with any model here.      vgx_items.py -> out/gg/vgx/items.json"""
import collections, itertools, json, os, pickle, random, sys, zipfile; sys.path.insert(0, 'experiments/gg'); import structure as ST
OUT = 'out/gg/vgx/'; os.makedirs(OUT, exist_ok=True); D = '/cs/research/pplv/comp_bridge/qclip/data/'; CAP = 4; rng = random.Random(0)
COL = dict(red='red', blue='blue', green='green', yellow='yellow', orange='orange', purple='purple', pink='pink', brown='brown', black='black', white='white', gray='gray', grey='gray', silver='silver', gold='gold', golden='gold', tan='tan')
MIX = {frozenset(x) for x in (('gray', 'silver'), ('tan', 'brown'), ('tan', 'gold'), ('brown', 'gold'), ('gold', 'yellow'))}
BODY = set('man woman boy girl person people guy lady child kid baby toddler men women player skier surfer snowboarder skateboarder rider batter catcher pitcher umpire crowd family couple gentleman male female adult teenager human skin face hand arm leg body foot head finger neck'.split())
FLIP = {'in front of': 'behind', 'above': 'under', 'over': 'under', 'on top of': 'under'}; SAME = {'behind': 'behind', 'under': 'under', 'below': 'under', 'beneath': 'under', 'underneath': 'under'}
st = pickle.load(open('out/gg/struct.pkl', 'rb')); cn, cm = collections.Counter(), collections.Counter(); [(cn.update(s['nouns']), cm.update(w for m in s['mods'] for w in m)) for ss in st['train'] for s in ss]; nouns = {w for w, k in cn.most_common(2500) if k >= 20}; ST.set_lemmas(json.load(open('out/gg/lemmas.json')))
meta = {m['image_id']: m for m in json.load(open(D + 'vg/raw/image_data.json'))}; aro = {int(x.split('/')[-1][:-4]) for x in zipfile.ZipFile(D + 'aro/raw/images.zip').namelist() if x.lower().endswith('.jpg') and '__MACOSX' not in x and x.split('/')[-1][:-4].isdigit()}; fresh = {i for i, m in meta.items() if m['coco_id'] is None and i not in aro}; print('photos to draw from', len(fresh), flush=True)
box = lambda o: [o.get(k, 0) for k in ('x', 'y', 'w', 'h')]
def match(u, v):
    """at most CAP disjoint pairs"""
    u, v = sorted(u), sorted(v); rng.shuffle(u); rng.shuffle(v); return list(zip(u, v))[:CAP]
one = {}
for a in json.load(open(D + 'vg/raw/attributes.json')):
    if a['image_id'] not in fresh: continue
    nc, cnt, bx = collections.defaultdict(set), collections.Counter(), {}
    for o in a['attributes']:
        n = ST.lem(o['names'][0].lower().strip() if o.get('names') else '', 'n')
        if n in nouns and ' ' not in n: cnt[n] += 1; bx[n] = box(o); nc[n] |= {COL[x.lower().strip()] for x in (o.get('attributes') or []) if x and x.lower().strip() in COL}
    one[a['image_id']] = {n: (next(iter(c)), bx[n]) for n, c in nc.items() if len(c) == 1 and cnt[n] == 1 and cm[next(iter(c))] >= 20 and n not in BODY}
tab = collections.defaultdict(lambda: collections.defaultdict(list))
for i, nc in one.items():
    for x, y in itertools.combinations(sorted(nc), 2):
        if nc[x][0] != nc[y][0]: tab[x, y][nc[x][0], nc[y][0]].append(i)
colour = [dict(g=f'{x} {y} {c} {d}', np=f'{x} {y}', n=[x, y], c=[c, d], a=a, b=b, ba=[one[a][x][1], one[a][y][1]], bb=[one[b][x][1], one[b][y][1]], mix=frozenset((c, d)) in MIX) for (x, y), t in sorted(tab.items()) for (c, d) in sorted(t) if c < d and (d, c) in t for a, b in match(t[c, d], t[d, c])]
fact = collections.defaultdict(dict); nm = lambda o: ST.lem((o.get('name') or (o.get('names') or [''])[0]).lower().strip(), 'n')
for a in json.load(open(D + 'vg/raw/relationships.json')):
    if a['image_id'] in fresh:
        for r in a['relationships']:
            p, s, o = r['predicate'].lower().strip(), r['subject'], r['object']; q = SAME.get(p)
            if p in FLIP: s, o, q = o, s, FLIP[p]
            x, y = nm(s), nm(o)
            if q and x != y and x in nouns and y in nouns and ' ' not in x + y: fact[x, q, y].setdefault(a['image_id'], [box(s), box(o)])
direction = [dict(g=' '.join(t), np=f'{t[0]} {t[2]}', n=[t[0], t[2]], p=t[1], a=a, b=b, ba=f[a], bb=h[b][::-1]) for t in sorted(fact) if t[0] < t[2] and t[::-1] in fact for f, h in [(fact[t], fact[t[::-1]])] for a, b in match(set(f) - set(h), set(h) - set(f))]
ph = sorted({x[k] for x in colour + direction for k in 'ab'}); old = sorted({i for f, q in (('pairs_items', 'swap'), ('pairs_rel_items', 'items')) for x in json.load(open(f'out/gg/arr/{f}.json'))[q] for i in (x['a'], x['b'])})
json.dump(dict(colour=colour, direction=direction, photos=ph, url={i: meta[i]['url'] for i in ph}, old=old), open(OUT + 'items.json', 'w'))
for n, q in (('colour', colour), ('direction', direction)): use = collections.Counter(x[k] for x in q for k in 'ab'); print(n, 'pairs', len(q), 'primary', sum(not x.get('mix') for x in q), 'descriptions', len({x['g'] for x in q}), 'noun pairs', len({x['np'] for x in q}), 'photos', len(use), 'most used photo', max(use.values()), collections.Counter(x.get('p') for x in q)); [print('   ', {k: x[k] for k in ('g', 'a', 'b')}) for x in rng.sample(q, 5)]
print('photos to fetch', len(ph), 'ITEMS DONE')
