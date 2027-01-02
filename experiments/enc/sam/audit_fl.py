"""Audit 3: 30 new fact-level items (true grouping vs ONE admissible alternative), fact object boxes drawn thinly.
usage: python audit_fl.py <sealed2/in dir> <sealed2_items_fl.json> <seen ids 1.json> <seen ids 2.json>
Writes <in>/audit3/sheet_*.jpg + README.txt and <in>/audit3_key/key.json (new files only).  The instance shown red is drawn at random
per item (audits 1 and 2 always gave the true 2+1 grouping two facts on red, which leaks the answer in part of the items)."""
import sys, os, io, json, random, zipfile, textwrap, collections
from PIL import Image, ImageDraw, ImageFont
S2, ITF = sys.argv[1], sys.argv[2]; AU, KD = S2 + '/audit3', S2 + '/audit3_key'; os.makedirs(AU); os.makedirs(KD)
SEED = 20270103; rng = random.Random(SEED)
IT = json.load(open(ITF))['items']; Z = zipfile.ZipFile(S2 + '/sealed2_photos.zip'); have = set(Z.namelist())
SEEN = set(json.load(open(sys.argv[3]))) | set(json.load(open(sys.argv[4])))
pool = [x for x in IT if f"{x['i']}.jpg" in have and x['alts_fl'] and x['i'] not in SEEN]
strata = [(('T1', 'T3'), 8), (('T4',), 10), (('T2',), 12)]; L = []
for tiers, n in strata:
    c = [x for x in pool if x['tier'][:2] in tiers]; print(tiers, 'available', len(c), 'drawn', n); L += rng.sample(c, n)
rng.shuffle(L)
import matplotlib; P = matplotlib.get_data_path() + '/fonts/ttf/DejaVuSans.ttf'; ft, ft2, ft3 = (ImageFont.truetype(P, s) for s in (17, 14, 11)); key = []
for s in range((len(L) + 8) // 9):
    S = Image.new('RGB', (1560, 1720), 'white'); d = ImageDraw.Draw(S)
    for k in range(9):
        t = s * 9 + k
        if t >= len(L): break
        x = L[t]; p = Image.open(io.BytesIO(Z.read(f"{x['i']}.jpg"))).convert('RGB'); f = min(505 / p.size[0], 420 / p.size[1])
        p = p.resize((int(p.size[0] * f), int(p.size[1] * f))); X, Y = (k % 3) * 520 + 5, (k // 3) * 570 + 5; g = ImageDraw.Draw(p); sx, sy = p.size[0] / x['size'][0], p.size[1] / x['size'][1]
        for z in x['facts']:   # fact object boxes: thin, one neutral colour, labelled with the object name only
            b = z['box']; r = [b[0] * sx, b[1] * sy, (b[0] + b[2]) * sx, (b[1] + b[3]) * sy]; g.rectangle(r, outline='yellow', width=1)
            w = g.textlength(z['o'], font=ft3); g.rectangle([r[0] + 1, r[1] + 1, r[0] + 3 + w, r[1] + 14], fill='black'); g.text((r[0] + 2, r[1] + 1), z['o'], font=ft3, fill='yellow')
        sw = rng.random() < .5; col = (1, 0) if sw else (0, 1)          # col[k] = colour index of instance k
        for k_, b in enumerate(x['who']):
            c = ('red', 'cyan')[col[k_]]; [g.rectangle([b[0] * sx - e, b[1] * sy - e, (b[0] + b[2]) * sx + e, (b[1] + b[3]) * sy + e], outline=c) for e in range(3)]
        q = [f"{z['p']} {z['o']}" for z in x['facts']]
        true = [[0, 1], [2, 3]] if x['kind'] == '22' else [[0, 1], [2]]   # groups on instance 0, instance 1
        alt = rng.choice(x['alts_fl']); on = alt if rng.random() < .5 else alt[::-1]   # alternative: groups on instance 0, instance 1
        byc = lambda gr: {('red', 'cyan')[col[k_]]: [q[a] for a in gr[k_]] for k_ in (0, 1)}
        opt = [true, on]; flip = rng.random() < .5; opt = opt[::-1] if flip else opt; shown = {n_: byc(o) for n_, o in zip('AB', opt)}
        key.append(dict(label=t + 1, sheet=s, i=x['i'], tier=x['tier'], kind=x['kind'], r1=x['r1'], right='B' if flip else 'A', alt=alt, n_alts=len(x['alts_fl']),
                        red_instance=1 if sw else 0, shown=shown, facts=x['facts'], who=x['who']))
        d.text((X, Y), f"{t + 1}: {x['noun']}", font=ft, fill='black'); yy = Y + 22
        for n_ in 'AB':
            for c, colr, pre in (('red', 'darkred', f'{n_}  red: '), ('cyan', 'teal', '     cyan: ')):
                for line in textwrap.wrap(pre + ', '.join(shown[n_][c]), 64, subsequent_indent='          ', drop_whitespace=False)[:2]: d.text((X, yy), line, font=ft2, fill=colr); yy += 16
        S.paste(p, (X, Y + 145))
    S.save(f'{AU}/sheet_{s}.jpg', quality=90)
open(AU + '/README.txt', 'x').write('sealed2 label audit 3 (fact-level rule): %d new items, numbered 1-%d on the sheets. Red / cyan boxes = the two instances; thin yellow boxes = the objects named in the facts '
    '(labelled with the object name; they may belong to either instance).\nPer item answer A, B, neither (a label is wrong / not visible) or both (both groupings true). Key stored separately (audit3_key/key.json): do not open it before answering.\n' % (len(L), len(L)))
with open(KD + '/key.json', 'x') as fh: json.dump(dict(seed=SEED, n=len(L), items=key), fh)
print('AUDIT3 DONE items', len(L), 'sheets', (len(L) + 8) // 9)
