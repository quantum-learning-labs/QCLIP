"""Fresh two-instance items by vgx_group_items.py's 'loose' rules, from VG photos in COCO train not used before.  fresh_items.py <out.json> <audit dir>"""
import sys, os, io, json, random, itertools, collections, zipfile, torch
O, AU = sys.argv[1:3]; E = os.getcwd(); os.chdir('/cs/research/pplv/comp_bridge/qclip_wt/gg'); src = open('experiments/gg/vgx_group_items.py').read()
W = {}; exec(src.split("import math\ndef put")[0].replace("R=json.load(open(D+'vg/raw/relationships.json'))", "R=[]"), W); exec("def put" + src.split("import math\ndef put")[1].split("\nWEAR=")[0], W); PART, iou, nm, bx, put = (W[k] for k in ('PART', 'iou', 'nm', 'bx', 'put'))
D = torch.load('out/gg/mask/items.pt', weights_only=False); imtr = {int(k): int(v) for k, v in torch.load('data/react/img_coco_train2017.pt', weights_only=False).items()}; meta = {int(r['image_id']): r for r in json.load(open('data/vg/raw/image_data.json'))}; row = lambda i: imtr.get(int(meta[i]['coco_id'])) if meta[i].get('coco_id') else None
bad = set(D['train'][:9500]) | set(D['held'][:500]); [bad.update(D[k]['row'].tolist()) for k in ('old', 'select', 'sealed')]; bad |= {row(x['i']) for x in json.load(open('out/gg/vgx/group_items.json')) if x['i'] in meta}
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
from PIL import Image, ImageDraw, ImageFont
import matplotlib; fp = matplotlib.get_data_path() + '/fonts/ttf/DejaVuSans.ttf'; ft = ImageFont.truetype(fp, 17); os.makedirs(AU, exist_ok=True); cz = zipfile.ZipFile('data/mscoco/raw/images/train2017.zip'); key = []; pick = rng.sample(range(len(L)), 36)
for s in range(4):
    S = Image.new('RGB', (1560, 1640), 'white'); d = ImageDraw.Draw(S)
    for k in range(9):
        t = s * 9 + k; x = L[pick[t]]; p = Image.open(io.BytesIO(cz.read(f"train2017/{int(meta[x['i']]['coco_id']):012d}.jpg"))).convert('RGB'); f = min(505 / p.size[0], 420 / p.size[1]); p = p.resize((int(p.size[0] * f), int(p.size[1] * f))); X, Y = (k % 3) * 520 + 5, (k // 3) * 545 + 5; g = ImageDraw.Draw(p)
        for b, c in zip(x['who'], ('red', 'cyan')): sx, sy = p.size[0] / x['size'][0], p.size[1] / x['size'][1]; [g.rectangle([b[0] * sx - e, b[1] * sy - e, (b[0] + b[2]) * sx + e, (b[1] + b[3]) * sy + e], outline=c) for e in range(3)]
        q = [f"{z['p']} {z['o']}" for z in x['facts']]; alt = rng.choice([(0, 2, 1, 3), (0, 3, 1, 2)]); flip = rng.random() < .5; sw = rng.random() < .5; alt = (alt[2], alt[3], alt[0], alt[1]) if sw else alt; opt = [(0, 1, 2, 3), alt]; opt = opt[::-1] if flip else opt; key.append(dict(item=pick[t], right='B' if flip else 'A'))
        S.paste(p, (X, Y + 100)); d.text((X, Y), f"{t}: {x['noun']}", font=ft, fill='black')
        for j, (nm_, o) in enumerate(zip('AB', opt)): d.text((X, Y + 22 + 36 * j), f"{nm_}  red: {q[o[0]]}, {q[o[1]]}"[:58], font=ft, fill='darkred'); d.text((X, Y + 40 + 36 * j), f"     cyan: {q[o[2]]}, {q[o[3]]}"[:60], font=ft, fill='teal')
    S.save(f'{AU}/pairs_{s}.jpg', quality=88)
json.dump(key, open(AU + '/key.json', 'w')); print('FRESH ITEMS DONE')
