"""Blind sheets: which of two region sets holds the loop?  loops_audit.py"""
import os, io, json, random, zipfile; from PIL import Image, ImageDraw, ImageFont; import matplotlib
E = '/cs/research/pplv/comp_bridge/qclip_wt/enc/out/enc/sam/'; GG = '/cs/research/pplv/comp_bridge/qclip_wt/gg/'; O = E + 'audit_loops/'; os.makedirs(O, exist_ok=True); fp = matplotlib.get_data_path() + '/fonts/ttf/DejaVuSans.ttf'; ft, fs = ImageFont.truetype(fp, 16), ImageFont.truetype(fp, 15)
meta = {int(r['image_id']): r for r in json.load(open(GG + 'data/vg/raw/image_data.json'))}; z = zipfile.ZipFile(GG + 'data/mscoco/raw/images/train2017.zip'); rng = random.Random(1); IT = [(n, k, x) for n in (3, 4) for k, x in enumerate(json.load(open(f'{E}loops{n}_items.json')))]; P = rng.sample([t for t in IT if t[0] == 3], 12) + rng.sample([t for t in IT if t[0] == 4], 12); key = []; COL = ['red', 'cyan', 'yellow', 'lime', 'magenta']
for s in range(4):
    S = Image.new('RGB', (1560, 1500), 'white'); d = ImageDraw.Draw(S)
    for q in range(6):
        t = s * 6 + q; n, k, x = P[t]; im = Image.open(io.BytesIO(z.read(f"train2017/{int(meta[x['i']]['coco_id']):012d}.jpg"))).convert('RGB'); f = min(380 / im.size[0], 370 / im.size[1]); im = im.resize((int(im.size[0] * f), int(im.size[1] * f))); X, Y = (q % 2) * 780 + 4, (q // 2) * 498 + 4; w, h = im.size
        nm = [x['names'][v] for v in x['loop']]; say = [f"{nm[j]}{j + 1} {p} {nm[(j + 1) % n]}{(j + 1) % n + 1}" if fw else f"{nm[(j + 1) % n]}{(j + 1) % n + 1} {p} {nm[j]}{j + 1}" for j, (fw, p) in enumerate(x['facts'])]
        d.text((X, Y), f'{t}: ' + '; '.join(say[:2]), font=ft, fill='black'); d.text((X, Y + 20), '    ' + '; '.join(say[2:]), font=ft, fill='black'); flip = rng.random() < .5; key.append(dict(shape=n, item=k, loop='B' if flip else 'A'))
        for j, (l, ks) in enumerate(zip('AB', (x['open'], x['loop']) if flip else (x['loop'], x['open']))):
            c = im.copy(); g = ImageDraw.Draw(c)
            for v in ks: b = x['box'][v]; r = [j_ for j_ in range(n) if nm[j_] == x['names'][v]][0]; g.rectangle([b[0] * w, b[1] * h, b[2] * w - 1, b[3] * h - 1], outline=COL[r], width=3); g.text((b[0] * w + 4, b[1] * h + 3), x['names'][v], font=fs, fill=COL[r], stroke_width=2, stroke_fill='black')
            S.paste(c, (X + j * 388, Y + 62)); d.text((X + j * 388, Y + 42), l, font=ft, fill='black')
    S.save(f'{O}loops_{s}.jpg', quality=88)
json.dump(key, open(O + 'key.json', 'w')); print('SHEETS DONE')
