"""Blind label audit: 48 random pairs per test -> sheets of 4 photos with two statements each, in random order.  The key stays on tails; no model score is used.   -> out/gg/vgx/audit/{sheet_NN.jpg, questions.json, key.json}"""
import io, json, os, random, zipfile; from PIL import Image, ImageDraw
O = 'out/gg/vgx/'; A = O + 'audit/'; os.makedirs(A, exist_ok=True); I = json.load(open(O + 'items.json')); D = json.load(open(O + 'drop.json')); gone = set(map(int, D['near_coco'])) | set(D['missing']); z = zipfile.ZipFile('data/vg/natural_pairs.zip'); rng = random.Random(7); Q = []
for t in ('colour', 'direction'):
    for x in rng.sample([x for x in I[t] if x['a'] not in gone and x['b'] not in gone and not x.get('mix')], 48):
        n, s = x['n'], (lambda c: f'a {c[0]} {x["n"][0]} and a {c[1]} {x["n"][1]}') if t == 'colour' else None; tx = [s(x['c']), s(x['c'][::-1])] if s else [f'a {n[0]} {x["p"]} a {n[1]}', f'a {n[1]} {x["p"]} a {n[0]}']
        for k, right in (('a', 0), ('b', 1)): f = rng.random() < .5; Q.append(dict(test=t, g=x['g'], photo=x[k], statements=tx[::-1] if f else tx, right=(1 - right if f else right) + 1))
rng.shuffle(Q); q = []
for s in range(0, len(Q), 4):
    sh = Image.new('RGB', (1320, 1000), 'white'); d = ImageDraw.Draw(sh)
    for j, x in enumerate(Q[s:s + 4]): im = Image.open(io.BytesIO(z.read(f'{x["photo"]}.jpg'))).convert('RGB'); im.thumbnail((640, 470)); p = (10 + 660 * (j % 2), 25 + 500 * (j // 2)); sh.paste(im, p); d.text((p[0], p[1] - 16), 'ABCD'[j], fill='red', font_size=16); q.append(dict(sheet=s // 4, letter='ABCD'[j], statement_1=x['statements'][0], statement_2=x['statements'][1]))
    sh.save(f'{A}sheet_{s // 4:02d}.jpg', quality=88)
json.dump(q, open(A + 'questions.json', 'w'), indent=0); json.dump(Q, open(A + 'key.json', 'w')); print('sheets', len(Q) // 4, 'AUDIT DONE')
