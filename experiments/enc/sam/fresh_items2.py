"""(photos outside COCO) Fresh two-instance items by vgx_group_items.py's 'loose' rules, from VG photos in COCO train not used before.  fresh_items.py <out.json> <audit dir>"""
import sys, os, io, json, random, itertools, collections, zipfile, torch
O = sys.argv[1]; E = os.getcwd(); os.chdir('/cs/research/pplv/comp_bridge/qclip_wt/gg'); src = open('experiments/gg/vgx_group_items.py').read()
W = {}; exec(src.split("import math\ndef put")[0].replace("R=json.load(open(D+'vg/raw/relationships.json'))", "R=[]"), W); exec("def put" + src.split("import math\ndef put")[1].split("\nWEAR=")[0], W); PART, iou, nm, bx, put = (W[k] for k in ('PART', 'iou', 'nm', 'bx', 'put'))
D = torch.load('out/gg/mask/items.pt', weights_only=False); imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; meta = {int(r['image_id']): r for r in json.load(open('data/vg/raw/image_data.json'))}; row = lambda i: None if meta[i].get('coco_id') else i
bad = {int(k.split('.')[0]) for k in zipfile.ZipFile('data/vg/natural_pairs.zip').namelist() if k.split('.')[0].isdigit()} | {x['i'] for x in json.load(open('out/gg/vgx/group_items.json'))}; print('photos already used', len(bad))
rng = random.Random(0); T = {}
for im in json.load(open('data/vg/raw/relationships.json')):
    i = int(im['image_id']); r_ = row(i)
    if r_ is None or r_ in bad or r_ in T: continue
    cnt, inst = collections.defaultdict(list), collections.defaultdict(list)
    for r in im['relationships']:
        for o in (r['subject'], r['object']): put(cnt[nm(o)], bx(o))
    for r in im['relationships']:
        s, o, p = r['subject'], r['object'], r['predicate'].lower().strip(); n, m = nm(s), nm(o)
        if n and m and n != m and n not in PART and len(cnt[m]) == 1: put(inst[n], bx(s), (p, m, bx(o)))
    c = []
    for n, v in inst.items():
        if len(cnt[n]) < 2: continue
        for (b1, q1), (b2, q2) in itertools.combinations(v, 2):
            if iou(b1, b2) >= .3: continue
            m1, m2 = {q[1] for q in q1}, {q[1] for q in q2}
            for x, y in itertools.combinations([q for q in q1 if q[1] not in m2], 2):
                for z, w in itertools.combinations([q for q in q2 if q[1] not in m1], 2):
                    if len({x[1], y[1], z[1], w[1]}) == 4 and all(iou(a[2], b[2]) < .5 for a, b in itertools.combinations((x, y, z, w), 2)): c.append((n, b1, b2, x, y, z, w))
    if c: q = rng.choice(c); T[r_] = dict(i=i, pool=0, size=(meta[i]['width'], meta[i]['height']), noun=q[0], men=[z[0] for z in cnt[q[0]]], who=q[1:3], facts=[dict(p=f[0], o=f[1], box=f[2]) for f in q[3:]])
L = [T[k] for k in sorted(T)]; rng.shuffle(L); print('fresh photos with an item', len(L)); L = L[:2000]; json.dump(L, open(O, 'w')); print('kept', len(L), 'nouns', collections.Counter(x['noun'] for x in L).most_common(6))
print('FRESH2 DONE')
